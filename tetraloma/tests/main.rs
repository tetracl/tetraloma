//! The integration tests of tetraloma, one module per file (Cargo.toml, [[test]]).

#[macro_use]
mod common;
mod any_mesh;
mod build_on_threads;
mod builder;
mod determinism;
mod facet_rule_permutation;
mod factor_invariance;
mod gmsh;
mod graph_coarsen;
mod high_order;
mod high_order_invariance;
mod index_map_threads;
mod io_threads;
mod kernel_invariance;
mod manifold_factors;
mod mixed_surface;
mod native_cpu;
mod native_geometry;
mod orient;
mod orient_threads;
mod parallel_threads;
mod partition_threads;
mod permutation_info;
mod permute_vertices;
mod precision;
mod pull_back;
mod quad_field_chunks;
mod scatter_threads;
mod sphere_area;
mod submesh;
mod submesh_threads;
mod tags_threads;
mod topology_counts;
mod unit_volume;
mod vtk;
