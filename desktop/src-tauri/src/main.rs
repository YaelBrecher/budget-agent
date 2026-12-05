// Tauri shell: starts the FastAPI sidecar (the Python agent), waits until it listens, then
// points the window at it. The sidecar is stopped when the app exits.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, Url};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

const PORT: u16 = 8765;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(90);

struct Sidecar(Mutex<Option<CommandChild>>);

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            let (mut events, child) = app
                .shell()
                .sidecar("budget-agent-server")?
                .args(["--port", &PORT.to_string(), "--no-browser"])
                .spawn()?;
            app.manage(Sidecar(Mutex::new(Some(child))));
            // Drain the sidecar's output so its pipe never fills up.
            tauri::async_runtime::spawn(async move { while events.recv().await.is_some() {} });

            let handle = app.handle().clone();
            thread::spawn(move || {
                let started = Instant::now();
                while started.elapsed() < STARTUP_TIMEOUT {
                    if TcpStream::connect(("127.0.0.1", PORT)).is_ok() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(250));
                }
                let url: Url = format!("http://127.0.0.1:{PORT}/").parse().expect("valid url");
                if let Some(window) = handle.get_webview_window("main") {
                    let _ = window.navigate(url);
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the app");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(child) = handle.state::<Sidecar>().0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}
