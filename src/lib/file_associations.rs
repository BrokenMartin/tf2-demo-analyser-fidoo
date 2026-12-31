//! File activation for the graphical analyser.
use std::path::PathBuf;

const EXTENSIONS: [&str; 3] = ["dem", "dkca", "tfd"];

pub fn startup_demo(args: impl IntoIterator<Item = std::ffi::OsString>) -> Option<PathBuf> {
    args.into_iter().map(PathBuf::from).find(|path| {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
    })
}

#[cfg(windows)]
pub fn choose_defaults() -> anyhow::Result<()> {
    use windows_sys::Win32::UI::Shell::{SHChangeNotify, SHCNE_ASSOCCHANGED, SHCNF_IDLIST};
    let exe = std::env::current_exe()?;
    let path = exe
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid Unicode in executable path"))?;
    register(path, set_string)?;
    // No item pointers are required for an association change.
    unsafe {
        SHChangeNotify(
            SHCNE_ASSOCCHANGED as i32,
            SHCNF_IDLIST,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    opener::open("ms-settings:defaultapps?registeredAppUser=TF2DemoAnalyser")?;
    Ok(())
}

#[cfg(windows)]
fn register(
    exe: &str,
    mut write: impl FnMut(&str, &str, &str) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let caps = r"Software\TF2DemoAnalyser\Capabilities";
    let icon = format!(r#""{exe}",0"#);
    let command = format!(r#""{exe}" "%1""#);
    write(caps, "ApplicationName", "TF2 Demo Analyser")?;
    write(
        caps,
        "ApplicationDescription",
        "Open and analyse Team Fortress 2 demos",
    )?;
    write(caps, "ApplicationIcon", &icon)?;
    for ext in EXTENSIONS {
        let id = format!("TF2DemoAnalyser.{ext}");
        let class = format!(r"Software\Classes\{id}");
        write(&class, "", &format!("Team Fortress 2 demo (.{ext})"))?;
        write(&format!(r"{class}\DefaultIcon"), "", &icon)?;
        write(&format!(r"{class}\shell\open\command"), "", &command)?;
        write(
            &format!(r"Software\Classes\.{ext}\OpenWithProgids"),
            &id,
            "",
        )?;
        write(
            &format!(r"{caps}\FileAssociations"),
            &format!(".{ext}"),
            &id,
        )?;
    }
    write(r"Software\RegisteredApplications", "TF2DemoAnalyser", caps)
}

#[cfg(windows)]
fn set_string(key: &str, name: &str, value: &str) -> std::io::Result<()> {
    use windows_sys::Win32::System::Registry::{RegSetKeyValueW, HKEY_CURRENT_USER, REG_SZ};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<_>>();
    let (key, name, value) = (wide(key), wide(name), wide(value));
    // All buffers remain alive for the call. REG_SZ includes the terminating NUL.
    let status = unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            name.as_ptr(),
            REG_SZ,
            value.as_ptr().cast(),
            std::mem::size_of_val(value.as_slice()) as u32,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(std::io::Error::from_raw_os_error(status as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_paths() {
        for file in ["match.dem", "a.dkca", "b.TFD", "ž 1.dem.dkca", "2.dem.tfd"] {
            assert_eq!(
                startup_demo(["--debug".into(), file.into()]),
                Some(file.into())
            );
        }
        assert_eq!(startup_demo(["--debug".into(), "other.txt".into()]), None);
    }

    #[cfg(windows)]
    #[test]
    fn registers_current_gui_without_setting_user_choices() {
        let mut values = std::collections::HashMap::new();
        for exe in [r"C:\old\gui.exe", r"D:\Mé demos\gui_stable.exe"] {
            register(exe, |key, name, data| {
                assert!(!key.contains("UserChoice"));
                values.insert((key.to_owned(), name.to_owned()), data.to_owned());
                Ok(())
            })
            .unwrap();
            let caps = &values[&(
                r"Software\RegisteredApplications".into(),
                "TF2DemoAnalyser".into(),
            )];
            for ext in [".dem", ".dkca", ".tfd"] {
                let id = &values[&(format!(r"{caps}\FileAssociations"), ext.into())];
                let key = format!(r"Software\Classes\{id}\shell\open\command");
                assert_eq!(values[&(key, String::new())], format!("\"{exe}\" \"%1\""));
            }
        }
    }
}
