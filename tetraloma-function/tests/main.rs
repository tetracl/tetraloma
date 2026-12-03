//! The integration tests of tetraloma-function, one module per file (Cargo.toml, [[test]]).

use tetraloma_element::{Family, MapType, Variant};
use tetraloma_function::ElementFamily;

mod dofmap;
mod parallel;
mod space;

pub(crate) fn ef(
    family: Family,
    degree: u32,
    variant: Variant,
    map: Option<MapType>,
) -> ElementFamily {
    ElementFamily {
        family,
        degree,
        variant,
        map,
    }
}

macro_rules! run_real {
    ($f:ident) => {{
        let client = tetraloma_testing::test_client();
        $f::<f32>(&client);
        if tetraloma_testing::supports::<f64>(&client) {
            $f::<f64>(&client);
        }
    }};
}
pub(crate) use run_real;
