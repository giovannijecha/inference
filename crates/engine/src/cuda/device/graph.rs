//! A session-owned CUDA stream and captured decode graph.

use std::{cell::Cell, ffi::c_void, marker::PhantomData, sync::Arc};

use super::context::Context;
use crate::{Error, Result};

const STREAM_NON_BLOCKING: u32 = 1;
const CAPTURE_THREAD_LOCAL: i32 = 1;

/// A graph and its nonblocking stream share the model's CUDA context.
/// Capture and launch use the same stream; a failed recapture leaves it unready.
pub(crate) struct Graph {
    context: Arc<Context>,
    stream: usize,
    executable: Option<usize>,
    // CUDA graph objects are not safe to access concurrently from host threads.
    _not_sync: PhantomData<Cell<()>>,
}

impl Graph {
    pub(in crate::cuda) fn new(context: &Arc<Context>) -> Result<Self> {
        let _current = context.enter()?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: the context is current, the output points to a live handle,
        // and CUDA owns the resulting stream until Graph::drop.
        context.api.check(
            unsafe { (context.api.stream_create)(&mut stream, STREAM_NON_BLOCKING) },
            "create CUDA graph stream",
        )?;
        Ok(Self {
            context: Arc::clone(context),
            stream: stream as usize,
            executable: None,
            _not_sync: PhantomData,
        })
    }

    pub(in crate::cuda) fn is_ready(&self) -> bool {
        self.executable.is_some()
    }

    pub(in crate::cuda) fn capture(
        &mut self,
        operation: impl FnOnce(usize) -> Result<()>,
    ) -> Result<()> {
        let _current = self.context.enter()?;
        let api = &self.context.api;
        let stream = self.stream as *mut c_void;
        if let Some(old) = self.executable.take() {
            // SAFETY: old is an executable graph owned by this context.
            api.check(
                unsafe { (api.graph_exec_destroy)(old as *mut c_void) },
                "destroy previous CUDA graph",
            )?;
        }
        // SAFETY: the stream belongs to the current context. Thread-local
        // capture is ended below on this same host thread in every path.
        api.check(
            unsafe { (api.stream_begin_capture)(stream, CAPTURE_THREAD_LOCAL) },
            "begin CUDA graph capture",
        )?;
        let result = operation(self.stream);
        let mut graph = std::ptr::null_mut();
        // SAFETY: this always balances a successful begin, including when
        // operation failed or invalidated capture. CUDA may return NULL then.
        let end = unsafe { (api.stream_end_capture)(stream, &mut graph) };
        if let Err(error) = result {
            if !graph.is_null() {
                // SAFETY: the returned graph belongs to the current context.
                api.check(unsafe { (api.graph_destroy)(graph) }, "discard CUDA graph")?;
            }
            return Err(error);
        }
        if end != 0 {
            if !graph.is_null() {
                // SAFETY: even an unsuccessful end may produce an owned graph.
                api.check(unsafe { (api.graph_destroy)(graph) }, "discard CUDA graph")?;
            }
            return api.check(end, "end CUDA graph capture");
        }
        if graph.is_null() {
            return Err(Error::device("CUDA graph capture returned no graph"));
        }
        let mut executable = std::ptr::null_mut();
        // SAFETY: the captured graph and output belong to the current context;
        // zero selects ordinary host launch with no special flags.
        let instantiate = api.check(
            unsafe { (api.graph_instantiate)(&mut executable, graph, 0) },
            "instantiate CUDA graph",
        );
        // SAFETY: instantiation does not transfer ownership of the source graph.
        let destroy = api.check(unsafe { (api.graph_destroy)(graph) }, "destroy CUDA graph");
        if let Err(error) = instantiate {
            if !executable.is_null() {
                // SAFETY: a failed instantiate may still have set the output.
                api.check(
                    unsafe { (api.graph_exec_destroy)(executable) },
                    "discard CUDA graph executable",
                )?;
            }
            destroy?;
            return Err(error);
        }
        if let Err(error) = destroy {
            // SAFETY: the successful instantiate returned an owned executable.
            let _ = api.check(
                unsafe { (api.graph_exec_destroy)(executable) },
                "discard CUDA graph executable",
            );
            return Err(error);
        }
        if executable.is_null() {
            return Err(Error::device(
                "CUDA graph instantiation returned no executable",
            ));
        }
        self.executable = Some(executable as usize);
        Ok(())
    }

    pub(in crate::cuda) fn launch_default(&self) -> Result<()> {
        let executable = self
            .executable
            .ok_or_else(|| Error::invalid("CUDA graph has not been captured"))?;
        let _current = self.context.enter()?;
        let api = &self.context.api;
        // SAFETY: the executable belongs to this current context. The
        // capture stream is independent of the replay stream; NULL selects
        // the same legacy stream used by the sequence upload and result copy.
        api.check(
            unsafe { (api.graph_launch)(executable as *mut c_void, std::ptr::null_mut()) },
            "launch CUDA graph on default stream",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        let Ok(_current) = self.context.enter() else {
            return;
        };
        // SAFETY: both handles are owned by this Graph and the context is
        // current. Destruction errors cannot be returned from Drop.
        unsafe {
            if let Some(executable) = self.executable.take() {
                (self.context.api.graph_exec_destroy)(executable as *mut c_void);
            }
            (self.context.api.stream_destroy)(self.stream as *mut c_void);
        }
    }
}
