//! One GUI per user. The OS releases the owner lock even on a crash.
//! The inbox lock serializes startup and delivery. A newer demo replaces any
//! unread demo, while launching without a path only asks for focus.
use std::fs::{File, TryLockError};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

pub struct Instance {
    _owner: File,
    inbox: File,
}

#[derive(Debug, PartialEq)]
pub enum Request {
    Focus,
    Open(PathBuf),
}

const PID_BYTES: u64 = 4;

impl Instance {
    pub fn acquire(root: &Path, demo: Option<&Path>) -> io::Result<Option<Self>> {
        std::fs::create_dir_all(root)?;
        let open = |name| {
            File::options()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(root.join(name))
        };
        let mut inbox = open("gui.inbox")?;
        inbox.lock()?;
        let owner = open("gui.lock")?;
        match owner.try_lock() {
            Ok(()) => {
                // Discard any undelivered request from a previous session.
                inbox.set_len(0)?;
                inbox.write_all(&std::process::id().to_le_bytes())?;
                inbox.unlock()?;
                Ok(Some(Self {
                    _owner: owner,
                    inbox,
                }))
            }
            Err(TryLockError::WouldBlock) => {
                let mut pid = [0; 4];
                inbox.read_exact(&mut pid)?;
                #[cfg(windows)]
                // The Explorer-launched process can grant foreground access to the GUI.
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(
                        u32::from_le_bytes(pid),
                    );
                }
                if let Some(path) = demo {
                    let bytes = serde_json::to_vec(&std::path::absolute(path)?)?;
                    inbox.set_len(PID_BYTES)?;
                    inbox.write_all(&bytes)?;
                } else if inbox.metadata()?.len() == PID_BYTES {
                    inbox.write_all(b"null")?;
                }
                Ok(None)
            }
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    fn take(&mut self) -> io::Result<Option<Request>> {
        if self.inbox.metadata()?.len() <= PID_BYTES {
            return Ok(None);
        }
        let inbox = &mut self.inbox;
        inbox.lock()?;
        let result = (|| {
            inbox.seek(io::SeekFrom::Start(PID_BYTES))?;
            let mut data = Vec::new();
            inbox.read_to_end(&mut data)?;
            inbox.set_len(PID_BYTES)?;
            let path: Option<PathBuf> = serde_json::from_slice(&data)?;
            Ok(Some(path.map_or(Request::Focus, Request::Open)))
        })();
        inbox.unlock()?;
        result
    }

    // Poll only the open handle, keeping the UI asleep between requests.
    pub fn listen(
        mut self,
        wake: impl Fn() + Send + 'static,
    ) -> io::Result<mpsc::Receiver<io::Result<Request>>> {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("gui-activation".into())
            .spawn(move || loop {
                if let Some(request) = self.take().transpose() {
                    let failed = request.is_err();
                    if tx.send(request).is_err() {
                        break;
                    }
                    wake();
                    if failed {
                        std::thread::sleep(Duration::from_secs(2));
                    }
                }
                std::thread::sleep(Duration::from_millis(100));
            })?;
        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_between_processes() -> io::Result<()> {
        const CHILD_ROOT: &str = "TF2_ANALYSER_INSTANCE_TEST_ROOT";
        let file = Path::new("záznam 1.dem.dkca");
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            let instance = Instance::acquire(Path::new(&root), None)?.unwrap();
            let rx = instance.listen(|| {})?;
            println!("listener ready");
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(10)).unwrap()?,
                Request::Open(std::path::absolute(file)?)
            );
            return Ok(());
        }
        let root = std::env::temp_dir().join(format!("tf2-process-test-{}", std::process::id()));
        let mut child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "lib::gui_instance::tests::forwards_between_processes",
                "--nocapture",
            ])
            .env(CHILD_ROOT, &root)
            .stdout(std::process::Stdio::piped())
            .spawn()?;
        use std::io::BufRead;
        let mut output = io::BufReader::new(child.stdout.take().unwrap()).lines();
        assert!(output.any(|line| line.unwrap().contains("listener ready")));
        assert!(Instance::acquire(&root, Some(file))?.is_none());
        assert!(child.wait()?.success());
        assert!(Instance::acquire(&root, None)?.is_some());
        std::fs::remove_file(root.join("gui.inbox"))?;
        std::fs::remove_file(root.join("gui.lock"))?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn forwards_latest_demo_and_releases_owner() -> io::Result<()> {
        let root = std::env::temp_dir().join(format!("tf2-instance-test-{}", std::process::id()));
        let mut primary = Instance::acquire(&root, None)?.unwrap();
        assert!(Instance::acquire(&root, None)?.is_none());
        assert_eq!(primary.take()?, Some(Request::Focus));
        for file in ["first.dem", "second.dkca", "třetí demo.dem.tfd"] {
            assert!(Instance::acquire(&root, Some(Path::new(file)))?.is_none());
        }
        assert!(Instance::acquire(&root, None)?.is_none());
        assert_eq!(
            primary.take()?,
            Some(Request::Open(std::path::absolute("třetí demo.dem.tfd")?))
        );
        assert_eq!(primary.take()?, None);
        drop(primary);
        assert!(Instance::acquire(&root, None)?.is_some());
        std::fs::remove_file(root.join("gui.inbox"))?;
        std::fs::remove_file(root.join("gui.lock"))?;
        std::fs::remove_dir(root)
    }
}
