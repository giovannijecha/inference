//! Thin line-oriented client; all framing and state live in inference-core.

use std::io::{BufRead, Write};

use inference_core::{Error, GenerationOptions, Model, StopReason, StreamEvent};

use super::CliError;

pub(super) fn run(
    model: &Model,
    context: usize,
    system: Option<&str>,
    options: GenerationOptions,
    mut input: impl BufRead,
    output: &mut impl Write,
) -> Result<(), CliError> {
    options.sampling.validate(model.tokenizer().vocab_size())?;
    let mut conversation = model.conversation(context, system)?;
    writeln!(
        output,
        "Chat ready ({context} context tokens). Type /reset or /exit."
    )?;
    let mut line = String::new();
    loop {
        write!(output, "You> ")?;
        output.flush()?;
        line.clear();
        if input.read_line(&mut line)? == 0 {
            writeln!(output)?;
            break;
        }
        let user = line.trim_end_matches(['\r', '\n']);
        match user {
            "/exit" => {
                writeln!(output)?;
                break;
            }
            "/reset" => {
                conversation.reset()?;
                writeln!(output, "Conversation cleared.")?;
                continue;
            }
            _ if user.trim().is_empty() => continue,
            _ => (),
        }
        write!(output, "Assistant> ")?;
        output.flush()?;
        let result = conversation.reply(user, options, |event| {
            if let StreamEvent::Text(text) = event {
                output.write_all(text.as_bytes())?;
                output.flush()?;
            }
            Ok(())
        });
        writeln!(output)?;
        match result {
            Ok(reply) => {
                let stop = match reply.stop_reason {
                    StopReason::EndOfSequence => "end of sequence",
                    StopReason::TokenLimit => "output limit",
                };
                writeln!(
                    output,
                    "[{} / {} context tokens; {stop}]",
                    conversation.position(),
                    conversation.capacity()
                )?;
            }
            Err(Error::Io(error)) => return Err(error.into()),
            Err(error) => eprintln!("{error}. Use /reset to clear the conversation."),
        }
    }
    Ok(())
}
