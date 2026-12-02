use anyhow::{Context as _, Result};
use collections::HashMap;
use futures::future::Shared;
use futures::{
    AsyncBufReadExt as _, StreamExt as _,
    channel::mpsc::{self},
    io::BufReader,
};
use gpui::{App, EntityId, Task, WeakEntity, Window};
use jupyter_protocol::{
    ExecutionState, JupyterKernelspec, JupyterMessage, KernelInfoReply,
    connection_info::{ConnectionInfo, Transport},
};
use jupyter_zmq_client::dirs;
use project::Fs;
use smol::net::TcpListener;
use std::{
    env,
    fmt::Debug,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

use uuid::Uuid;

use super::{KernelSession, RunningKernel, start_kernel_tasks};

#[derive(Debug, Clone)]
pub struct LocalKernelSpecification {
    pub name: String,
    pub path: PathBuf,
    pub kernelspec: JupyterKernelspec,
}

impl PartialEq for LocalKernelSpecification {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.path == other.path
    }
}

impl Eq for LocalKernelSpecification {}

impl LocalKernelSpecification {
    #[must_use]
    fn command(
        &self,
        connection_path: &PathBuf,
        project_env: Option<&HashMap<String, String>>,
    ) -> Result<std::process::Command> {
        let argv = &self.kernelspec.argv;

        anyhow::ensure!(!argv.is_empty(), "Empty argv in kernelspec {}", self.name);
        anyhow::ensure!(argv.len() >= 2, "Invalid argv in kernelspec {}", self.name);
        anyhow::ensure!(
            argv.iter().any(|arg| arg == "{connection_file}"),
            "Missing 'connection_file' in argv in kernelspec {}",
            self.name
        );

        let mut cmd = util::command::new_std_command(&argv[0]);

        for arg in &argv[1..] {
            if arg == "{connection_file}" {
                cmd.arg(connection_path);
            } else {
                cmd.arg(arg);
            }
        }

        // Order matters: the project environment is the ambient one, so the
        // kernelspec's own `env` goes on top of it and wins any clash — a
        // kernelspec is written for this one kernel and is the more specific
        // source. Logged by COUNT, not by key: this map is the user's shell
        // environment and does not belong in a log file.
        if let Some(project_env) = project_env {
            log::info!(
                "LocalKernelSpecification: applying project environment to command: {} variables",
                project_env.len()
            );
            cmd.envs(project_env);
        }

        if let Some(env) = &self.kernelspec.env {
            log::info!(
                "LocalKernelSpecification: applying env to command: {:?}",
                env.keys()
            );
            cmd.envs(env);
        } else {
            log::info!("LocalKernelSpecification: no env in kernelspec");
        }

        Ok(cmd)
    }
}

/// Read `path` into a map of variables. A MISSING file is the normal case and
/// says nothing; a file that exists but cannot be read or parsed is worth one
/// warning, because the user asked for it and silently ignoring it would look
/// like the variables simply did not work.
///
/// Values are never logged — a `.env` is where secrets live.
async fn load_env_file(path: Option<PathBuf>, fs: &Arc<dyn Fs>) -> Option<HashMap<String, String>> {
    let path = path?;
    if !fs.is_file(&path).await {
        return None;
    }
    match fs.open_sync(&path).await {
        Ok(file) => {
            let vars: HashMap<String, String> = dotenvy::from_read_iter(file)
                .filter_map(Result::ok)
                .collect();
            log::info!(
                "LocalKernelSpecification: applying {} variables from env file {path:?}",
                vars.len()
            );
            Some(vars)
        }
        Err(error) => {
            log::warn!("failed to read env file {path:?}: {error:#}");
            None
        }
    }
}

// Find a set of open ports. This creates a listener with port set to 0. The listener will be closed at the end when it goes out of scope.
// There's a race condition between closing the ports and usage by a kernel, but it's inherent to the Jupyter protocol.
async fn peek_ports(ip: IpAddr) -> Result<[u16; 5]> {
    let mut addr_zeroport: SocketAddr = SocketAddr::new(ip, 0);
    addr_zeroport.set_port(0);
    let mut ports: [u16; 5] = [0; 5];
    for i in 0..5 {
        let listener = TcpListener::bind(addr_zeroport).await?;
        let addr = listener.local_addr()?;
        ports[i] = addr.port();
    }
    Ok(ports)
}

pub struct NativeRunningKernel {
    pub process: util::process::Child,
    connection_path: PathBuf,
    _process_status_task: Option<Task<()>>,
    _message_tasks: Option<Task<()>>,
    pub working_directory: PathBuf,
    pub request_tx: mpsc::Sender<JupyterMessage>,
    pub stdin_tx: mpsc::Sender<JupyterMessage>,
    pub execution_state: ExecutionState,
    pub kernel_info: Option<KernelInfoReply>,
    interrupt_mode: Option<String>,
}

impl Debug for NativeRunningKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunningKernel")
            .field("process", &*self.process)
            .finish()
    }
}

impl NativeRunningKernel {
    pub fn new<S: KernelSession + 'static>(
        kernel_specification: LocalKernelSpecification,
        entity_id: EntityId,
        working_directory: PathBuf,
        project_env: Shared<Task<Option<HashMap<String, String>>>>,
        env_file: Option<PathBuf>,
        fs: Arc<dyn Fs>,
        session: WeakEntity<S>,
        window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Box<dyn RunningKernel>>> {
        window.spawn(cx, async move |cx| {
            let ip = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
            let ports = peek_ports(ip).await?;

            let connection_info = ConnectionInfo {
                transport: Transport::TCP,
                ip: ip.to_string(),
                stdin_port: ports[0],
                control_port: ports[1],
                hb_port: ports[2],
                shell_port: ports[3],
                iopub_port: ports[4],
                signature_scheme: "hmac-sha256".to_string(),
                key: uuid::Uuid::new_v4().to_string(),
                kernel_name: Some(format!("zed-{}", kernel_specification.name)),
            };

            let runtime_dir = dirs::runtime_dir();
            fs.create_dir(&runtime_dir)
                .await
                .with_context(|| format!("Failed to create jupyter runtime dir {runtime_dir:?}"))?;
            // The path must be unique per launch, not just per entity: on
            // restart the old kernel's Drop deletes its connection file, which
            // would race with a relaunch reusing the same path.
            let connection_path =
                runtime_dir.join(format!("kernel-zed-{entity_id}-{}.json", Uuid::new_v4()));
            let content = serde_json::to_string(&connection_info)?;
            fs.atomic_write(connection_path.clone(), content).await?;

            let interrupt_mode = kernel_specification.kernelspec.interrupt_mode.clone();
            // The shell/direnv environment is the ambient layer; a `.env` is
            // more specific than the ambient shell and less specific than a
            // kernelspec written for this kernel, so it goes between them.
            let mut inherited_env = project_env.await.unwrap_or_default();
            if let Some(from_file) = load_env_file(env_file, &fs).await {
                inherited_env.extend(from_file);
            }
            let inherited_env = (!inherited_env.is_empty()).then_some(inherited_env);
            let mut cmd =
                kernel_specification.command(&connection_path, inherited_env.as_ref())?;
            cmd.current_dir(&working_directory);

            let mut process = util::process::Child::spawn_interruptible(
                cmd,
                std::process::Stdio::piped(),
                std::process::Stdio::piped(),
                std::process::Stdio::piped(),
            )?;

            // Readiness handshake (phase 31): rather than hoping a fixed sleep
            // is enough, wait until the kernel answers on its heartbeat socket.
            // zmq queues the REQ ping until the kernel binds the port, so the
            // echo IS the readiness signal — fast kernels proceed immediately,
            // slow machines aren't cut off at an arbitrary 500ms. While
            // waiting, watch the process so a kernel that dies during startup
            // (missing ipykernel, broken interpreter) reports its own stderr
            // instead of a cryptic socket error.
            enum StartupOutcome {
                Ready,
                HeartbeatFailed(anyhow::Error),
                Exited(std::process::ExitStatus),
                TimedOut,
            }
            const READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
            const EXIT_POLL: std::time::Duration = std::time::Duration::from_millis(100);

            // Scoped so both racing futures (and their borrows of `process`)
            // are dropped before the outcome handling below touches it again.
            let outcome = {
                let heartbeat = async {
                    let mut heartbeat =
                        jupyter_zmq_client::create_client_heartbeat_connection(&connection_info).await?;
                    heartbeat.single_heartbeat().await?;
                    anyhow::Ok(())
                };
                let watch = async {
                    let deadline = std::time::Instant::now() + READY_TIMEOUT;
                    loop {
                        if let Ok(Some(exit_status)) = process.try_status() {
                            return StartupOutcome::Exited(exit_status);
                        }
                        if std::time::Instant::now() >= deadline {
                            return StartupOutcome::TimedOut;
                        }
                        cx.background_executor().timer(EXIT_POLL).await;
                    }
                };
                futures::pin_mut!(heartbeat);
                futures::pin_mut!(watch);
                match futures::future::select(heartbeat, watch).await {
                    futures::future::Either::Left((Ok(()), _)) => StartupOutcome::Ready,
                    futures::future::Either::Left((Err(error), _)) => {
                        StartupOutcome::HeartbeatFailed(error)
                    }
                    futures::future::Either::Right((outcome, _)) => outcome,
                }
            };
            match outcome {
                StartupOutcome::Ready => {}
                StartupOutcome::HeartbeatFailed(error) => {
                    process.kill().ok();
                    anyhow::bail!("kernel heartbeat failed during startup: {error}");
                }
                StartupOutcome::Exited(exit_status) => {
                    let mut stderr_content = String::new();
                    if let Some(mut stderr) = process.stderr.take() {
                        let mut bytes = Vec::new();
                        if futures::AsyncReadExt::read_to_end(&mut stderr, &mut bytes)
                            .await
                            .is_ok()
                        {
                            stderr_content = String::from_utf8_lossy(&bytes).to_string();
                        }
                    }
                    anyhow::bail!(
                        "kernel process exited before connecting (status: {exit_status:?})\n{stderr_content}"
                    );
                }
                StartupOutcome::TimedOut => {
                    process.kill().ok();
                    anyhow::bail!(
                        "kernel did not answer its heartbeat within {READY_TIMEOUT:?} — \
                         the process was killed"
                    );
                }
            }

            let session_id = Uuid::new_v4().to_string();

            let iopub_socket = jupyter_zmq_client::create_client_iopub_connection(
                &connection_info,
                "",
                &session_id,
            )
            .await?;
            let control_socket =
                jupyter_zmq_client::create_client_control_connection(&connection_info, &session_id)
                    .await?;

            let peer_identity = jupyter_zmq_client::peer_identity_for_session(&session_id)?;
            let shell_socket = jupyter_zmq_client::create_client_shell_connection_with_identity(
                &connection_info,
                &session_id,
                peer_identity.clone(),
            )
            .await?;
            let stdin_socket = jupyter_zmq_client::create_client_stdin_connection_with_identity(
                &connection_info,
                &session_id,
                peer_identity,
            )
            .await?;

            let (request_tx, stdin_tx, message_tasks) = start_kernel_tasks(
                session.clone(),
                iopub_socket,
                shell_socket,
                control_socket,
                stdin_socket,
                cx,
            );

            let stderr = process.stderr.take();
            let stdout = process.stdout.take();

            // The last stderr lines are kept so a kernel that dies AFTER
            // connecting can report its own error, not just a bare exit
            // status (phase 31).
            let stderr_tail: Arc<std::sync::Mutex<std::collections::VecDeque<String>>> =
                Arc::default();
            const STDERR_TAIL_LINES: usize = 20;

            cx.spawn({
                let stderr_tail = stderr_tail.clone();
                async move |_cx| {
                    use futures::future::Either;

                    // A kernel writing to stderr is NOT a kernel reporting an
                    // error: the Jupyter convention is that stdout carries the
                    // user program's output while stderr carries diagnostics,
                    // and evcxr (Rust) puts EVERYTHING there — `Compiling
                    // {crate}` progress, warnings, notes. Logging each of those
                    // lines at ERROR filled the log with failures for runs that
                    // succeeded. Real failures are reported by the process-exit
                    // path below, which logs at ERROR and quotes `stderr_tail`.
                    let stderr_lines = match stderr {
                        Some(s) => Either::Left(BufReader::new(s).lines().map(|line| (true, line))),
                        None => Either::Right(futures::stream::empty()),
                    };
                    let stdout_lines = match stdout {
                        Some(s) => Either::Left(BufReader::new(s).lines().map(|line| (false, line))),
                        None => Either::Right(futures::stream::empty()),
                    };
                    let mut lines = futures::stream::select(stderr_lines, stdout_lines);
                    while let Some((is_stderr, Ok(line))) = lines.next().await {
                        if is_stderr {
                            log::info!("kernel stderr: {}", line);
                            // Tracked by the STREAM the line arrived on, not by
                            // its log level, so the death-diagnostics tail is
                            // unaffected by how loudly stderr is logged.
                            if let Ok(mut tail) = stderr_tail.lock() {
                                if tail.len() >= STDERR_TAIL_LINES {
                                    tail.pop_front();
                                }
                                tail.push_back(line);
                            }
                        } else {
                            log::info!("kernel: {}", line);
                        }
                    }
                }
            })
            .detach();

            let status = process.status();

            let process_status_task = cx.spawn(async move |cx| {
                let error_message = match status.await {
                    Ok(status) => {
                        if status.success() {
                            log::info!("kernel process exited successfully");
                            session
                                .update(cx, |session, cx| {
                                    session.kernel_exited(cx);
                                    cx.notify();
                                })
                                .ok();
                            return;
                        }

                        format!("kernel process exited with status: {:?}", status)
                    }
                    Err(err) => {
                        format!("kernel process exited with error: {:?}", err)
                    }
                };

                // Attach the kernel's own last words, if any were captured.
                let error_message = match stderr_tail.lock() {
                    Ok(tail) if !tail.is_empty() => {
                        let lines: Vec<&str> = tail.iter().map(String::as_str).collect();
                        format!("{error_message}\nkernel stderr:\n{}", lines.join("\n"))
                    }
                    _ => error_message,
                };

                log::error!("{}", error_message);

                session
                    .update(cx, |session, cx| {
                        session.kernel_errored(error_message, cx);

                        cx.notify();
                    })
                    .ok();
            });

            anyhow::Ok(Box::new(Self {
                process,
                request_tx,
                stdin_tx,
                working_directory,
                _process_status_task: Some(process_status_task),
                _message_tasks: Some(message_tasks),
                connection_path,
                execution_state: ExecutionState::Idle,
                kernel_info: None,
                interrupt_mode,
            }) as Box<dyn RunningKernel>)
        })
    }
}

impl RunningKernel for NativeRunningKernel {
    fn request_tx(&self) -> mpsc::Sender<JupyterMessage> {
        self.request_tx.clone()
    }

    fn stdin_tx(&self) -> mpsc::Sender<JupyterMessage> {
        self.stdin_tx.clone()
    }

    fn working_directory(&self) -> &PathBuf {
        &self.working_directory
    }

    fn execution_state(&self) -> &ExecutionState {
        &self.execution_state
    }

    fn set_execution_state(&mut self, state: ExecutionState) {
        self.execution_state = state;
    }

    fn kernel_info(&self) -> Option<&KernelInfoReply> {
        self.kernel_info.as_ref()
    }

    fn set_kernel_info(&mut self, info: KernelInfoReply) {
        self.kernel_info = Some(info);
    }

    fn force_shutdown(&mut self, _window: &mut Window, _cx: &mut App) -> Task<anyhow::Result<()>> {
        self.kill();
        Task::ready(Ok(()))
    }

    fn kill(&mut self) {
        self._process_status_task.take();
        self._message_tasks.take();
        self.request_tx.close_channel();
        self.stdin_tx.close_channel();
        self.process.kill().ok();
    }

    fn interrupt(&self) {
        // Kernels that declare `interrupt_mode: "message"` in their kernelspec
        // ask for a control-channel interrupt_request INSTEAD of an OS-level
        // signal (Jupyter spec); sending a console event to such a kernel
        // could kill it outright if it installed no handler.
        if self.interrupt_mode.as_deref() == Some("message") {
            let message: JupyterMessage = jupyter_protocol::InterruptRequest {}.into();
            if let Err(error) = self.request_tx().try_send(message) {
                log::error!("failed to send interrupt request: {error}");
            }
            return;
        }
        if let Err(error) = self.process.interrupt() {
            log::warn!(
                "failed to interrupt kernel via OS signal ({error:#}); \
                 falling back to message-based interrupt"
            );
            let message: JupyterMessage = jupyter_protocol::InterruptRequest {}.into();
            if let Err(error) = self.request_tx().try_send(message) {
                log::error!("failed to send fallback interrupt request: {error}");
            }
        }
    }
}

impl Drop for NativeRunningKernel {
    fn drop(&mut self) {
        std::fs::remove_file(&self.connection_path).ok();
        self.kill();
    }
}

async fn read_kernelspec_at(
    // Path should be a directory to a jupyter kernelspec, as in
    // /usr/local/share/jupyter/kernels/python3
    kernel_dir: PathBuf,
    fs: &dyn Fs,
) -> Result<LocalKernelSpecification> {
    let path = kernel_dir;
    let kernel_name = if let Some(kernel_name) = path.file_name() {
        kernel_name.to_string_lossy().into_owned()
    } else {
        anyhow::bail!("Invalid kernelspec directory: {path:?}");
    };

    if !fs.is_dir(path.as_path()).await {
        anyhow::bail!("Not a directory: {path:?}");
    }

    let expected_kernel_json = path.join("kernel.json");
    let spec = fs.load(expected_kernel_json.as_path()).await?;
    let spec = serde_json::from_str::<JupyterKernelspec>(&spec)?;

    Ok(LocalKernelSpecification {
        name: kernel_name,
        path,
        kernelspec: spec,
    })
}

/// Read a directory of kernelspec directories
async fn read_kernels_dir(path: PathBuf, fs: &dyn Fs) -> Result<Vec<LocalKernelSpecification>> {
    let mut kernelspec_dirs = fs.read_dir(&path).await?;

    let mut valid_kernelspecs = Vec::new();
    while let Some(path) = kernelspec_dirs.next().await {
        match path {
            Ok(path) => {
                if fs.is_dir(path.as_path()).await
                    && let Ok(kernelspec) = read_kernelspec_at(path, fs).await
                {
                    valid_kernelspecs.push(kernelspec);
                }
            }
            Err(err) => log::warn!("Error reading kernelspec directory: {err:?}"),
        }
    }

    Ok(valid_kernelspecs)
}

pub async fn local_kernel_specifications(fs: Arc<dyn Fs>) -> Result<Vec<LocalKernelSpecification>> {
    let mut data_dirs = dirs::data_dirs();

    // Pick up any kernels from conda or conda environment
    if let Ok(conda_prefix) = env::var("CONDA_PREFIX") {
        let conda_prefix = PathBuf::from(conda_prefix);
        let conda_data_dir = conda_prefix.join("share").join("jupyter");
        data_dirs.push(conda_data_dir);
    }

    // Search for kernels inside the base python environment
    let command = util::command::new_command("python")
        .arg("-c")
        .arg("import sys; print(sys.prefix)")
        .output()
        .await;

    if let Ok(command) = command
        && command.status.success()
    {
        let python_prefix = String::from_utf8(command.stdout);
        if let Ok(python_prefix) = python_prefix {
            let python_prefix = PathBuf::from(python_prefix.trim());
            let python_data_dir = python_prefix.join("share").join("jupyter");
            data_dirs.push(python_data_dir);
        }
    }

    let kernel_dirs = data_dirs
        .iter()
        .map(|dir| dir.join("kernels"))
        .map(|path| read_kernels_dir(path, fs.as_ref()))
        .collect::<Vec<_>>();

    let kernel_dirs = futures::future::join_all(kernel_dirs).await;
    let kernel_dirs = kernel_dirs
        .into_iter()
        .filter_map(Result::ok)
        .flatten()
        .collect::<Vec<_>>();

    Ok(kernel_dirs)
}

#[cfg(test)]
mod test {
    use super::*;
    use std::path::PathBuf;

    use gpui::TestAppContext;
    use project::FakeFs;
    use serde_json::json;

    #[gpui::test]
    async fn test_get_kernelspecs(cx: &mut TestAppContext) {
        let fs = FakeFs::new(cx.executor());
        fs.insert_tree(
            "/jupyter",
            json!({
                ".zed": {
                    "settings.json": r#"{ "tab_size": 8 }"#,
                    "tasks.json": r#"[{
                        "label": "cargo check",
                        "command": "cargo",
                        "args": ["check", "--all"]
                    },]"#,
                },
                "kernels": {
                    "python": {
                        "kernel.json": r#"{
                            "display_name": "Python 3",
                            "language": "python",
                            "argv": ["python3", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                            "env": {}
                        }"#
                    },
                    "deno": {
                        "kernel.json": r#"{
                            "display_name": "Deno",
                            "language": "typescript",
                            "argv": ["deno", "run", "--unstable", "--allow-net", "--allow-read", "https://deno.land/std/http/file_server.ts", "{connection_file}"],
                            "env": {}
                        }"#
                    }
                },
            }),
        )
        .await;

        let mut kernels = read_kernels_dir(PathBuf::from("/jupyter/kernels"), fs.as_ref())
            .await
            .unwrap();

        kernels.sort_by(|a, b| a.name.cmp(&b.name));

        assert_eq!(
            kernels.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
            vec!["deno", "python"]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_with_env(
        env: Option<std::collections::HashMap<String, String>>,
    ) -> LocalKernelSpecification {
        LocalKernelSpecification {
            name: "python3".into(),
            path: PathBuf::from("/kernels/python3"),
            kernelspec: JupyterKernelspec {
                argv: vec![
                    "python".into(),
                    "-m".into(),
                    "ipykernel_launcher".into(),
                    "-f".into(),
                    "{connection_file}".into(),
                ],
                display_name: "Python 3".into(),
                language: "python".into(),
                metadata: None,
                interrupt_mode: None,
                env,
            },
        }
    }

    fn env_of(cmd: &std::process::Command) -> HashMap<String, String> {
        cmd.get_envs()
            .filter_map(|(key, value)| {
                Some((
                    key.to_string_lossy().into_owned(),
                    value?.to_string_lossy().into_owned(),
                ))
            })
            .collect()
    }

    /// The project environment is the ambient one and the kernelspec is written
    /// for this one kernel, so on a clash the kernelspec has to win — otherwise
    /// a stray shell variable could redirect a kernel away from the interpreter
    /// its spec names.
    #[test]
    fn test_kernelspec_env_wins_over_the_project_environment() {
        let mut kernelspec_env = std::collections::HashMap::new();
        kernelspec_env.insert("SHARED".to_string(), "from-kernelspec".to_string());
        kernelspec_env.insert("ONLY_KERNELSPEC".to_string(), "yes".to_string());

        let mut project_env = HashMap::default();
        project_env.insert("SHARED".to_string(), "from-project".to_string());
        project_env.insert("APS_CLIENT_ID".to_string(), "from-shell".to_string());

        let spec = spec_with_env(Some(kernelspec_env));
        let cmd = spec
            .command(&PathBuf::from("/tmp/connection.json"), Some(&project_env))
            .expect("the command should build");
        let env = env_of(&cmd);

        assert_eq!(
            env.get("SHARED").map(String::as_str),
            Some("from-kernelspec")
        );
        assert_eq!(env.get("ONLY_KERNELSPEC").map(String::as_str), Some("yes"));
        // The whole point of the phase: a variable that exists only in the
        // user's shell/direnv environment reaches the kernel.
        assert_eq!(
            env.get("APS_CLIENT_ID").map(String::as_str),
            Some("from-shell")
        );
    }

    /// A `.env` is more specific than the ambient shell and less specific than
    /// a kernelspec written for this kernel, so it must sit between them.
    #[gpui::test]
    async fn test_env_file_layers_between_the_shell_and_the_kernelspec(
        cx: &mut gpui::TestAppContext,
    ) {
        let fs = fs::FakeFs::new(cx.executor());
        fs.insert_tree(
            util::path!("/project"),
            serde_json::json!({
                ".env": "# a comment\nAPS_CLIENT_ID=from-env-file\nexport SHARED=from-env-file\nQUOTED=\"has spaces\"\n\n",
            }),
        )
        .await;

        let fs: Arc<dyn Fs> = fs;
        let from_file = load_env_file(Some(util::path!("/project/.env").into()), &fs)
            .await
            .expect("the env file should load");

        assert_eq!(
            from_file.get("APS_CLIENT_ID").map(String::as_str),
            Some("from-env-file"),
            "a plain KEY=value is read"
        );
        assert_eq!(
            from_file.get("SHARED").map(String::as_str),
            Some("from-env-file"),
            "an `export ` prefix is handled"
        );
        assert_eq!(
            from_file.get("QUOTED").map(String::as_str),
            Some("has spaces"),
            "quotes are stripped and the value kept whole"
        );
        assert!(!from_file.contains_key("# a comment"));
    }

    /// A missing `.env` is the normal case and must not be an error.
    #[gpui::test]
    async fn test_a_missing_env_file_is_not_an_error(cx: &mut gpui::TestAppContext) {
        let fs = fs::FakeFs::new(cx.executor());
        fs.insert_tree(util::path!("/project"), serde_json::json!({}))
            .await;
        let fs: Arc<dyn Fs> = fs;

        assert!(
            load_env_file(Some(util::path!("/project/.env").into()), &fs)
                .await
                .is_none()
        );
        assert!(load_env_file(None, &fs).await.is_none());
    }

    /// A kernel with no project environment to inherit must still launch.
    #[test]
    fn test_command_builds_without_a_project_environment() {
        let spec = spec_with_env(None);
        let cmd = spec
            .command(&PathBuf::from("/tmp/connection.json"), None)
            .expect("the command should build");
        assert!(env_of(&cmd).is_empty());
    }
}
