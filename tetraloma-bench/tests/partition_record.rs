//! M19 A11: validates `docs/perf/data/m19-partition-{macmini,kathleen}.json` and the generated
//! tables in `docs/perf/partition.md` (between `<!-- BEGIN GENERATED M19; do not edit -->` and
//! `<!-- END GENERATED M19 -->`, under `### macmini` and `### kathleen`, columns
//! `Graph | Parts | Partitioner | Median (s) | IQR (s) | Edge cut | Cut / Scotch | Imbalance (%)`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::Value;

const BEGIN_MARKER: &str = "<!-- BEGIN GENERATED M19; do not edit -->";
const END_MARKER: &str = "<!-- END GENERATED M19 -->";
const GRAPHS: [(&str, u64); 2] = [
    ("tetrahedra n=56", 1_053_696),
    ("hex/prism/pyramid n=41", 208_444),
];
const NPARTS: [u64; 3] = [4, 8, 64];
const PARTITIONERS: [&str; 3] = ["multilevel", "metis", "scotch"];

fn read_or_pending(rel: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(rel);
    match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            unimplemented!("pending M19.T5: missing {rel}")
        }
        Err(e) => panic!("failed to read {}: {e}", path.display()),
    }
}

#[test]
#[ignore = "pending M19.T5"]
fn partition_report_covers_m7_graphs_and_targets() {
    let report = read_or_pending("docs/perf/partition.md");
    let start = report.find(BEGIN_MARKER).expect("missing M19 BEGIN marker");
    let end = report.find(END_MARKER).expect("missing M19 END marker");
    assert!(start < end, "M19 markers out of order");
    let generated = &report[start + BEGIN_MARKER.len()..end];

    let mut table_rows: BTreeMap<(String, String, u64, String), (f64, u64)> = BTreeMap::new();
    let mut cur_target = String::new();
    for line in generated.lines().map(str::trim) {
        if let Some(h) = line.strip_prefix("### ") {
            cur_target = h.trim().to_owned();
        } else if line.starts_with('|') && !line.contains("---") && !line.contains("Partitioner") {
            let c: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
            if c.len() >= 6
                && let (Ok(np), Ok(med), Ok(cut)) = (
                    c[1].parse::<u64>(),
                    c[3].parse::<f64>(),
                    c[5].replace([',', '_'], "").parse::<u64>(),
                )
            {
                table_rows.insert(
                    (cur_target.clone(), c[0].to_owned(), np, c[2].to_owned()),
                    (med, cut),
                );
            }
        }
    }

    for (target, rel) in [
        ("macmini", "docs/perf/data/m19-partition-macmini.json"),
        ("kathleen", "docs/perf/data/m19-partition-kathleen.json"),
    ] {
        let doc: Value = serde_json::from_str(&read_or_pending(rel))
            .unwrap_or_else(|e| panic!("{rel}: invalid JSON: {e}"));
        assert_eq!(doc["target"].as_str(), Some(target), "{rel}: target");
        assert_eq!(doc["profile"].as_str(), Some("release"), "{rel}: profile");
        for f in ["cpu_model", "commit", "date", "command"] {
            assert!(
                doc[f].as_str().is_some_and(|s| !s.is_empty()),
                "{rel}: missing {f}"
            );
        }
        let mut by_key: BTreeMap<(&str, u64, &str), &Value> = BTreeMap::new();
        for r in doc["records"].as_array().expect("records array") {
            let key = (
                r["graph"].as_str().expect("graph"),
                r["nparts"].as_u64().expect("nparts"),
                r["partitioner"].as_str().expect("partitioner"),
            );
            assert!(by_key.insert(key, r).is_none(), "{rel}: duplicate {key:?}");
        }
        for (graph, expected_v) in GRAPHS {
            for nparts in NPARTS {
                let sc_cut = by_key[&(graph, nparts, "scotch")]["edge_cut"]
                    .as_u64()
                    .expect("scotch cut");
                assert!(sc_cut > 0, "{rel}: zero scotch cut");
                for part in PARTITIONERS {
                    let what = format!("{target} {graph} nparts={nparts} {part}");
                    let r = by_key
                        .get(&(graph, nparts, part))
                        .unwrap_or_else(|| panic!("{rel}: missing {what}"));
                    assert_eq!(r["num_vertices"].as_u64(), Some(expected_v), "{what}");
                    assert_eq!(r["seed"].as_u64(), Some(0), "{what}");
                    let times = r["times_s"].as_array().expect("times_s");
                    assert_eq!(times.len(), 5, "{what}: 5 timed runs");
                    assert!(
                        times.iter().all(|t| t.as_f64().is_some_and(|v| v > 0.0)),
                        "{what}"
                    );
                    let (med, iqr, min, max) = (
                        r["median_s"].as_f64().expect("median_s"),
                        r["iqr_s"].as_f64().expect("iqr_s"),
                        r["min_s"].as_f64().expect("min_s"),
                        r["max_s"].as_f64().expect("max_s"),
                    );
                    assert!(
                        min > 0.0 && min <= med && med <= max && iqr >= 0.0,
                        "{what}"
                    );
                    let cut = r["edge_cut"].as_u64().expect("edge_cut");
                    let imb = r["weighted_imbalance"]
                        .as_f64()
                        .expect("weighted_imbalance");
                    let ratio = r["cut_ratio_to_scotch"]
                        .as_f64()
                        .expect("cut_ratio_to_scotch");
                    assert!(cut > 0 && imb >= 0.0, "{what}");
                    assert!(
                        (ratio - cut as f64 / sc_cut as f64).abs() <= 1e-4,
                        "{what}: ratio"
                    );
                    if part == "multilevel" {
                        assert!(imb <= 0.05, "{what}: imbalance {imb} > 0.05");
                        assert!(
                            u128::from(cut) * 100 <= 125 * u128::from(sc_cut),
                            "{what}: cut > 1.25x scotch"
                        );
                    }
                    let &(md_med, md_cut) = table_rows
                        .get(&(target.to_owned(), graph.to_owned(), nparts, part.to_owned()))
                        .unwrap_or_else(|| panic!("docs/perf/partition.md missing row for {what}"));
                    assert_eq!(md_cut, cut, "{what}: markdown cut {md_cut} != JSON {cut}");
                    assert!(
                        (md_med - med).abs() <= med * 1e-2 + 1e-3,
                        "{what}: markdown median"
                    );
                }
            }
        }
    }
}
