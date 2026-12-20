//! Anthropic Messages text and client-tool compatibility.

pub(crate) mod emit;
pub(crate) mod request;

use crate::{
    ModelView,
    chat_exec::{ChatJob, ChatProtocol},
};

pub(crate) fn prepare_messages_job<'a>(
    server: &mut ModelView<'a, '_>,
    request: request::MessagesRequest,
) -> crate::error::Result<ChatJob<'a>> {
    let mut job = crate::chat_exec::prepare_chat_job(server, request.chat)?;
    job.meta.id = job.meta.id.replacen("chatcmpl-", "msg_", 1);
    job.meta.protocol = ChatProtocol::Messages;
    Ok(job)
}
