//! Isolates one question about the gRPC/tonic transport, with no distributed query involved and
//! nothing about the library's behaviour faked:
//!
//!   Can the worker successfully initialize a `CoordinatorChannel` stream — publishing the plan, so
//!   that it serves `ExecuteTask` for that task — while the coordinator has observed nothing and is
//!   about to time out?
//!
//! If establishment always failed on both ends together, it would be a usable commitment signal and
//! no `GoAhead` message would be needed. But a server cannot know whether its response was
//! delivered: the worker returns `Ok` and its response headers go on the wire, and until the
//! coordinator receives them it is free to time out. Anything the coordinator does then — including
//! resetting the stream — reaches a worker that has already accepted the task.
//!
//! A byte-level proxy withholds the worker's response headers so this is deterministic rather than
//! timing-dependent. The connection is left open, so the worker sees nothing wrong; this models a
//! response in flight or lost, not a broken worker.
#[cfg(all(feature = "integration", test))]
mod tests {
    use datafusion::common::Result;
    use datafusion::common::runtime::SpawnedTask;
    use datafusion::execution::{SessionStateBuilder, TaskContext};
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion_distributed::{
        ChannelResolver, CoordinatorToWorkerMsg, ExecuteTaskRequest, ProducerHeadSpec,
        SessionStateBuilderExt, SetPlanRequest, TaskKey, Worker, assert_snapshot, grpc,
    };
    use datafusion_proto::physical_plan::{AsExecutionPlan, DefaultPhysicalExtensionCodec};
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use futures::StreamExt;
    use http::HeaderMap;
    use prost::Message;
    use std::error::Error;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tonic::transport::Server;
    use url::Url;
    use uuid::Uuid;

    #[tokio::test(flavor = "multi_thread")]
    async fn worker_is_committed_while_its_response_is_in_flight() -> Result<(), Box<dyn Error>> {
        let (worker_url, _worker) = spawn_worker().await?;
        let (proxy_url, _proxy) =
            spawn_response_withholding_proxy(worker_url.port().expect("worker url has a port"))
                .await?;

        let resolver = grpc::DefaultChannelResolver::default();
        let task_key = TaskKey {
            query_id: Uuid::new_v4(),
            stage_id: 1,
            task_number: 0,
        };

        // The coordinator establishes the channel and sends the plan. Its response is withheld on
        // the wire, so this call never resolves.
        let mut client = resolver.get_worker_client_for_url(&proxy_url).await?;
        let request = set_plan_request(task_key, &proxy_url)?;
        let c2w =
            futures::stream::once(async move { CoordinatorToWorkerMsg::SetPlanRequest(request) })
                // The real coordinator holds the request stream open for the whole query.
                .chain(futures::stream::pending())
                .boxed();
        let mut establishment = Box::pin(async move {
            client
                .coordinator_channel(HeaderMap::new(), c2w)
                .await
                .map(|_| ())
        });

        // Drive establishment concurrently with the probe. If it ever resolves, the response was not
        // really withheld and the whole scenario would be meaningless, so fail loudly.
        let served = tokio::select! {
            resolved = &mut establishment => {
                panic!("the coordinator observed establishment: {resolved:?}")
            }
            served = worker_serves_the_task(&resolver, &worker_url, task_key) => served?,
        };

        // The worker published the plan and serves the task: it considers the task its own.
        assert!(
            served,
            "the worker should have completed initialization and published the plan"
        );
        // Meanwhile the coordinator has learned nothing, and is still waiting. Whatever it does
        // next is too late: the worker has already accepted the task.
        assert!(
            futures::poll!(&mut establishment).is_pending(),
            "the coordinator must not have observed establishment yet"
        );

        // The coordinator does not wait forever: the connection eventually breaks (a deadline, a
        // load balancer, TCP giving up) and its establishment call fails. So it really does fail,
        // and would place the task elsewhere.
        drop(_proxy);
        let err = tokio::time::timeout(Duration::from_secs(5), establishment)
            .await
            .expect("the coordinator's establishment call should have failed by now")
            .expect_err("establishment must not report success");

        // And this is everything the coordinator has to decide on. It says nothing about whether the
        // worker received the plan, let alone accepted it and started pulling: a bare
        // `Unknown`-code transport failure, indistinguishable from what a worker that died before
        // ever reading the request would produce.
        assert_snapshot!(
            err.to_string(),
            @r#"External error: code: 'Unknown error', message: "transport error", source: tonic::transport::Error(Transport, hyper::Error(Io, Custom { kind: BrokenPipe, error: "stream closed because of a broken pipe" }))"#
        );

        Ok(())
    }

    // ---------------------------------------------------------------- helpers

    /// Asks the worker to execute the task and *polls* the resulting stream. The gRPC client is
    /// lazy: `execute_task` returns partition streams before issuing the RPC, so only polling shows
    /// whether the worker actually serves the task. Uses a connection that bypasses the proxy.
    async fn worker_serves_the_task(
        resolver: &grpc::DefaultChannelResolver,
        worker_url: &Url,
        task_key: TaskKey,
    ) -> Result<bool, Box<dyn Error>> {
        let mut client = resolver.get_worker_client_for_url(worker_url).await?;
        let mut streams = client
            .execute_task(
                HeaderMap::new(),
                ExecuteTaskRequest {
                    task_key,
                    target_partition_start: 0,
                    target_partition_end: 1,
                    producer_head_spec: ProducerHeadSpec::None,
                },
                ExecutionPlanMetricsSet::new(),
                &distributed_task_ctx(),
            )
            .await?;

        // The plan is an `EmptyExec`, so a served task means a clean end-of-stream. An unserved one
        // means an error (the worker waits for a plan that never arrives) or no answer at all.
        match tokio::time::timeout(Duration::from_secs(3), streams.remove(0).next()).await {
            Ok(None) | Ok(Some(Ok(_))) => Ok(true),
            Ok(Some(Err(_))) | Err(_) => Ok(false),
        }
    }

    /// A stock `Worker` behind a real tonic server. The returned task must be held for as long as
    /// the worker is needed: dropping it shuts the server down.
    async fn spawn_worker() -> Result<(Url, SpawnedTask<()>), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();

        let worker = SpawnedTask::spawn(async move {
            let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
            let _ = Server::builder()
                .add_service(Worker::default().into_worker_server())
                .serve_with_incoming(incoming)
                .await;
        });

        Ok((Url::parse(&format!("http://127.0.0.1:{port}"))?, worker))
    }

    /// A TCP proxy that forwards coordinator->worker traffic untouched and withholds the worker's
    /// response from the moment its first HEADERS frame appears, leaving the connection open.
    async fn spawn_response_withholding_proxy(
        worker_port: u16,
    ) -> Result<(Url, SpawnedTask<()>), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();

        let proxy = SpawnedTask::spawn(async move {
            // Held so the per-connection tasks live as long as this accept loop does.
            let mut connections = vec![];
            while let Ok((inbound, _)) = listener.accept().await {
                let Ok(outbound) = TcpStream::connect(("127.0.0.1", worker_port)).await else {
                    continue;
                };
                connections.push(SpawnedTask::spawn(async move {
                    let (mut from_coordinator, mut to_coordinator) = inbound.into_split();
                    let (mut from_worker, mut to_worker) = outbound.into_split();
                    let _ = tokio::join!(
                        tokio::io::copy(&mut from_coordinator, &mut to_worker),
                        withhold_response_headers(&mut from_worker, &mut to_coordinator),
                    );
                }));
            }
        });

        Ok((Url::parse(&format!("http://127.0.0.1:{port}"))?, proxy))
    }

    /// Forwards HTTP/2 frames from the worker to the coordinator until the first HEADERS frame on a
    /// request stream, which carries the response the coordinator is waiting for. That frame is
    /// withheld and this never returns, so the coordinator keeps waiting on a connection that stays
    /// healthy from the worker's side. Everything before it (SETTINGS, WINDOW_UPDATE, ...) is
    /// forwarded so the connection establishes normally.
    async fn withhold_response_headers<R, W>(from: &mut R, to: &mut W) -> std::io::Result<()>
    where
        R: AsyncReadExt + Unpin,
        W: AsyncWriteExt + Unpin,
    {
        const HEADERS: u8 = 0x1;
        let mut header = [0u8; 9];
        loop {
            from.read_exact(&mut header).await?;
            let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
            let frame_type = header[3];
            let stream_id = u32::from_be_bytes([header[5] & 0x7f, header[6], header[7], header[8]]);
            let mut payload = vec![0u8; len];
            from.read_exact(&mut payload).await?;

            if frame_type == HEADERS && stream_id != 0 {
                return futures::future::pending().await;
            }
            to.write_all(&header).await?;
            to.write_all(&payload).await?;
            to.flush().await?;
        }
    }

    /// The simplest possible executable plan: what it computes is irrelevant, only whether the
    /// worker publishes it.
    fn set_plan_request(task_key: TaskKey, url: &Url) -> Result<SetPlanRequest, Box<dyn Error>> {
        let plan = Arc::new(EmptyExec::new(Arc::new(
            datafusion::arrow::datatypes::Schema::empty(),
        )));
        let plan_proto =
            PhysicalPlanNode::try_from_physical_plan(plan, &DefaultPhysicalExtensionCodec {})?
                .encode_to_vec();

        Ok(SetPlanRequest {
            task_key,
            task_count: 1,
            plan_proto,
            work_unit_feed_declarations: vec![],
            target_worker_url: url.clone(),
            query_start_time_ns: 0,
        })
    }

    /// A task context carrying the distributed config that the gRPC client reads.
    fn distributed_task_ctx() -> Arc<TaskContext> {
        SessionStateBuilder::new()
            .with_default_features()
            .with_distributed_planner()
            .build()
            .task_ctx()
    }
}
