mod cdp;
mod install;
mod serve;

fn usage() -> ! {
    eprintln!("sophia browser sidecar — managed Chromium for sophia
usage (via the sophia dispatcher):
  sophia install <headless|browser>   download+install (resumable)
  sophia use <browser|headless>       default mode for sidecar launches
  sophia browser status               show installs + resolved browser
  sophia browser run <url> [--screenshot PATH] [--headless] [--w N] [--h N]
                                      one-shot: open url, shoot, exit
  sophia browser serve                stdio JSON tool server (harness/webui)
env:
  SOPHIA_BROWSERD_EXEC     force browser binary
  SOPHIA_BROWSERD_HEADLESS run headless");
    std::process::exit(2)
}

fn main() {
    // default SIGPIPE behavior: die silently when stdout closes early (e.g. `| head`)
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = &args[1.min(args.len())..];
    match cmd {
        "install" => std::process::exit(install::cmd_install(rest)),
        "use" => std::process::exit(install::cmd_use(rest)),
        "status" => std::process::exit(install::cmd_status()),
        "serve" => std::process::exit(serve::run()),
        "run" => {
            let url = rest.first().cloned().unwrap_or_else(|| "https://example.com".into());
            let mut shot: Option<String> = None;
            let mut headless = install::mode().as_deref() == Some("headless");
            let mut w = 1280;
            let mut h = 800;
            let mut it = rest.iter().cloned();
            it.next();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--screenshot" => shot = it.next(),
                    "--headless" => headless = true,
                    "--w" => w = it.next().and_then(|s| s.parse().ok()).unwrap_or(w),
                    "--h" => h = it.next().and_then(|s| s.parse().ok()).unwrap_or(h),
                    _ => {}
                }
            }
            let exec = install::resolve_browser().unwrap_or_else(|| {
                eprintln!("no browser found; run: sophia install browser");
                std::process::exit(1);
            });
            let opts = cdp::LaunchOpts {
                executable: exec,
                headless: headless || std::env::var("SOPHIA_BROWSERD_HEADLESS").is_ok(),
                width: w,
                height: h,
                profile_dir: install::data_dir().join("profile"),
            };
            let mut b = match cdp::launch(&opts, Some(&url)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("launch failed: {e}");
                    std::process::exit(1);
                }
            };
            if let Some(path) = shot {
                match b.screenshot(&path) {
                    Ok(n) => println!("screenshot: {path} ({n} bytes)"),
                    Err(e) => {
                        eprintln!("screenshot failed: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                match b.eval("location.href") {
                    Ok(v) => println!("page: {v}"),
                    Err(e) => eprintln!("eval failed: {e}"),
                }
            }
        }
        _ => usage(),
    }
}