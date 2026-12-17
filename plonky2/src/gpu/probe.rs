//! CUDA-independent policy shared with CPU-only unit tests.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Basic,
    Full,
}

pub(crate) fn requested(gpu: Option<&str>, full: Option<&str>) -> Option<Mode> {
    match gpu {
        Some("full") => Some(Mode::Full),
        Some("1") if full == Some("1") => Some(Mode::Full),
        Some("1") => Some(Mode::Basic),
        _ => None,
    }
}

pub(crate) fn check_count(status: i32, count: i32) -> Result<(), i32> {
    // The count output is not valid on a runtime error.
    if status != 0 || count <= 0 {
        Err(status)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_preset_cannot_opt_in_by_itself() {
        for gpu in [None, Some("0"), Some("true"), Some(""), Some("FULL")] {
            assert_eq!(requested(gpu, Some("1")), None);
            assert_eq!(requested(gpu, None), None);
        }
    }

    #[test]
    fn explicit_modes_select_the_pipeline() {
        assert_eq!(requested(Some("1"), None), Some(Mode::Basic));
        assert_eq!(requested(Some("1"), Some("1")), Some(Mode::Full));
        assert_eq!(requested(Some("full"), None), Some(Mode::Full));
    }

    #[test]
    fn only_success_with_visible_devices_allows_initialization() {
        assert_eq!(check_count(0, 0), Err(0));
        // Initialization error, insufficient driver, no device.
        for code in [3, 35, 100] {
            assert_eq!(check_count(code, 1), Err(code));
        }
        assert_eq!(check_count(0, 1), Ok(()));
        assert_eq!(check_count(0, 2), Ok(()));
    }
}
