//! Per-frame byte steppers for `GrammarState`.

use super::{
    schema::{CompiledSchema, ObjectSpec, SchemaNode},
    state::{
        ArrPhase, Branch, Frame, NumPhase, ObjPhase, StrPhase, expand_expect, finish_value, is_ws,
        push_frame, push_ws, step_branch,
    },
};

fn push_state(stack: Vec<Frame>, out: &mut Vec<Branch>) {
    out.push(Branch {
        stack,
        done: false,
        ws_run: 0,
    });
}

pub(super) fn step_string(branch: &Branch, phase: &StrPhase, b: u8, out: &mut Vec<Branch>) {
    let mut stack = branch.stack.clone();
    match phase {
        StrPhase::Normal => {
            if b == b'"' {
                stack.pop();
                finish_value(stack, out);
            } else if b == b'\\' {
                *stack.last_mut().unwrap() = Frame::InString {
                    phase: StrPhase::Escape,
                };
                push_state(stack, out);
            } else if b >= 0x20 {
                push_state(stack, out);
            }
        }
        StrPhase::Escape => {
            if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                *stack.last_mut().unwrap() = Frame::InString {
                    phase: StrPhase::Normal,
                };
                push_state(stack, out);
            } else if b == b'u' {
                *stack.last_mut().unwrap() = Frame::InString {
                    phase: StrPhase::Unicode(4),
                };
                push_state(stack, out);
            }
        }
        StrPhase::Unicode(rem) => {
            if b.is_ascii_hexdigit() {
                let next = if *rem <= 1 {
                    StrPhase::Normal
                } else {
                    StrPhase::Unicode(*rem - 1)
                };
                *stack.last_mut().unwrap() = Frame::InString { phase: next };
                push_state(stack, out);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_key(
    schema: &CompiledSchema,
    branch: &Branch,
    obj_node: usize,
    seen_mask: u64,
    phase: &StrPhase,
    buf: &[u8],
    b: u8,
    out: &mut Vec<Branch>,
) {
    let SchemaNode::Object(spec) = schema.node(obj_node) else {
        return;
    };
    let mut stack = branch.stack.clone();
    match phase {
        StrPhase::Normal => {
            if b == b'"' {
                let Ok(key_str) = std::str::from_utf8(buf) else {
                    return;
                };
                let (val_node, new_mask) = if let Some((idx, (_, prop_node))) = spec
                    .properties
                    .iter()
                    .enumerate()
                    .find(|(_, (name, _))| name == key_str)
                {
                    if (seen_mask & (1u64 << idx)) != 0 {
                        return;
                    }
                    (*prop_node, seen_mask | (1u64 << idx))
                } else if let Some(add_node) = spec.additional {
                    (add_node, seen_mask)
                } else {
                    return;
                };
                stack.pop();
                if let Some(Frame::InObject {
                    seen_mask: sm,
                    phase: op,
                    ..
                }) = stack.last_mut()
                {
                    *sm = new_mask;
                    *op = ObjPhase::ExpectColon(val_node);
                }
                push_state(stack, out);
            } else if b == b'\\' {
                if spec.additional.is_some() {
                    let mut next_buf = buf.to_vec();
                    next_buf.push(b);
                    *stack.last_mut().unwrap() = Frame::InKey {
                        obj_node,
                        seen_mask,
                        phase: StrPhase::Escape,
                        buf: next_buf,
                    };
                    push_state(stack, out);
                }
            } else if b >= 0x20 {
                let mut next_buf = buf.to_vec();
                next_buf.push(b);
                if (spec.additional.is_none() && !key_prefix_allowed(spec, seen_mask, &next_buf))
                    || next_buf.len() > 256
                {
                    return;
                }
                *stack.last_mut().unwrap() = Frame::InKey {
                    obj_node,
                    seen_mask,
                    phase: StrPhase::Normal,
                    buf: next_buf,
                };
                push_state(stack, out);
            }
        }
        StrPhase::Escape => {
            if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                let mut next_buf = buf.to_vec();
                next_buf.push(b);
                *stack.last_mut().unwrap() = Frame::InKey {
                    obj_node,
                    seen_mask,
                    phase: StrPhase::Normal,
                    buf: next_buf,
                };
                push_state(stack, out);
            } else if b == b'u' {
                *stack.last_mut().unwrap() = Frame::InKey {
                    obj_node,
                    seen_mask,
                    phase: StrPhase::Unicode(4),
                    buf: buf.to_vec(),
                };
                push_state(stack, out);
            }
        }
        StrPhase::Unicode(rem) => {
            if b.is_ascii_hexdigit() {
                let next = if *rem <= 1 {
                    StrPhase::Normal
                } else {
                    StrPhase::Unicode(*rem - 1)
                };
                *stack.last_mut().unwrap() = Frame::InKey {
                    obj_node,
                    seen_mask,
                    phase: next,
                    buf: buf.to_vec(),
                };
                push_state(stack, out);
            }
        }
    }
}

fn key_prefix_allowed(spec: &ObjectSpec, seen_mask: u64, prefix: &[u8]) -> bool {
    spec.properties.iter().enumerate().any(|(idx, (name, _))| {
        (seen_mask & (1u64 << idx)) == 0 && name.as_bytes().starts_with(prefix)
    })
}

pub(super) fn step_number(
    schema: &CompiledSchema,
    branch: &Branch,
    integer_only: bool,
    phase: &NumPhase,
    b: u8,
    out: &mut Vec<Branch>,
) {
    let next_phase = match phase {
        NumPhase::AfterMinus => match b {
            b'0' => Some(NumPhase::Zero),
            b'1'..=b'9' => Some(NumPhase::IntDigits),
            _ => None,
        },
        NumPhase::Zero => match b {
            b'.' if !integer_only => Some(NumPhase::AfterDot),
            b'e' | b'E' if !integer_only => Some(NumPhase::AfterExp),
            _ => None,
        },
        NumPhase::IntDigits => match b {
            b'0'..=b'9' => Some(NumPhase::IntDigits),
            b'.' if !integer_only => Some(NumPhase::AfterDot),
            b'e' | b'E' if !integer_only => Some(NumPhase::AfterExp),
            _ => None,
        },
        NumPhase::AfterDot => b.is_ascii_digit().then_some(NumPhase::FracDigits),
        NumPhase::FracDigits => match b {
            b'0'..=b'9' => Some(NumPhase::FracDigits),
            b'e' | b'E' => Some(NumPhase::AfterExp),
            _ => None,
        },
        NumPhase::AfterExp => match b {
            b'+' | b'-' => Some(NumPhase::AfterExpSign),
            b'0'..=b'9' => Some(NumPhase::ExpDigits),
            _ => None,
        },
        NumPhase::AfterExpSign | NumPhase::ExpDigits => {
            b.is_ascii_digit().then_some(NumPhase::ExpDigits)
        }
    };
    if let Some(np) = next_phase {
        let mut stack = branch.stack.clone();
        *stack.last_mut().unwrap() = Frame::InNumber {
            integer_only,
            phase: np,
        };
        push_state(stack, out);
        return;
    }
    if matches!(
        phase,
        NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
    ) {
        let mut stack = branch.stack.clone();
        stack.pop();
        let mut finished = Vec::new();
        finish_value(stack, &mut finished);
        for fb in finished {
            step_branch(schema, &fb, b, out);
        }
    }
}

pub(super) fn step_object(
    schema: &CompiledSchema,
    branch: &Branch,
    node: usize,
    seen_mask: u64,
    phase: &ObjPhase,
    b: u8,
    out: &mut Vec<Branch>,
) {
    if is_ws(b) {
        push_ws(branch, out);
        return;
    }
    let SchemaNode::Object(spec) = schema.node(node) else {
        return;
    };
    let mut stack = branch.stack.clone();
    match phase {
        ObjPhase::Start => {
            if b == b'}' && (seen_mask & spec.required_mask) == spec.required_mask {
                stack.pop();
                finish_value(stack, out);
            } else if b == b'"' && has_more_keys(spec, seen_mask) {
                push_frame(
                    stack,
                    Frame::InKey {
                        obj_node: node,
                        seen_mask,
                        phase: StrPhase::Normal,
                        buf: Vec::new(),
                    },
                    out,
                );
            }
        }
        ObjPhase::ExpectKey => {
            if b == b'"' && has_more_keys(spec, seen_mask) {
                push_frame(
                    stack,
                    Frame::InKey {
                        obj_node: node,
                        seen_mask,
                        phase: StrPhase::Normal,
                        buf: Vec::new(),
                    },
                    out,
                );
            }
        }
        ObjPhase::ExpectColon(val_node) => {
            if b == b':' {
                expand_expect(schema, stack, *val_node, out);
            }
        }
        ObjPhase::AfterValue => {
            if b == b'}' && (seen_mask & spec.required_mask) == spec.required_mask {
                stack.pop();
                finish_value(stack, out);
            } else if b == b',' && has_more_keys(spec, seen_mask) {
                *stack.last_mut().unwrap() = Frame::InObject {
                    node,
                    seen_mask,
                    phase: ObjPhase::ExpectKey,
                };
                push_state(stack, out);
            }
        }
    }
}

fn has_more_keys(spec: &ObjectSpec, seen_mask: u64) -> bool {
    if spec.additional.is_some() {
        return true;
    }
    let all_mask = if spec.properties.len() == 64 {
        u64::MAX
    } else {
        (1u64 << spec.properties.len()) - 1
    };
    (seen_mask & all_mask) != all_mask
}

pub(super) fn step_array(
    schema: &CompiledSchema,
    branch: &Branch,
    item_node: usize,
    phase: &ArrPhase,
    b: u8,
    out: &mut Vec<Branch>,
) {
    if is_ws(b) {
        push_ws(branch, out);
        return;
    }
    let mut stack = branch.stack.clone();
    match phase {
        ArrPhase::Start => {
            if b == b']' {
                stack.pop();
                finish_value(stack, out);
            } else {
                let mut expanded = Vec::new();
                expand_expect(schema, stack, item_node, &mut expanded);
                for eb in expanded {
                    step_branch(schema, &eb, b, out);
                }
            }
        }
        ArrPhase::ExpectElem => {
            let mut expanded = Vec::new();
            expand_expect(schema, stack, item_node, &mut expanded);
            for eb in expanded {
                step_branch(schema, &eb, b, out);
            }
        }
        ArrPhase::AfterElem => {
            if b == b']' {
                stack.pop();
                finish_value(stack, out);
            } else if b == b',' {
                *stack.last_mut().unwrap() = Frame::InArray {
                    item_node,
                    phase: ArrPhase::ExpectElem,
                };
                push_state(stack, out);
            }
        }
    }
}

pub(super) fn step_any_object(
    schema: &CompiledSchema,
    branch: &Branch,
    b: u8,
    out: &mut Vec<Branch>,
) {
    if is_ws(b) {
        push_ws(branch, out);
        return;
    }
    let mut stack = branch.stack.clone();
    match stack.last().unwrap() {
        Frame::InAnyObjectStart => {
            if b == b'}' {
                stack.pop();
                finish_value(stack, out);
            } else if b == b'"' {
                *stack.last_mut().unwrap() = Frame::InAnyObjectReadingKey;
                push_frame(
                    stack,
                    Frame::InString {
                        phase: StrPhase::Normal,
                    },
                    out,
                );
            }
        }
        Frame::InAnyObjectExpectKey if b == b'"' => {
            *stack.last_mut().unwrap() = Frame::InAnyObjectReadingKey;
            push_frame(
                stack,
                Frame::InString {
                    phase: StrPhase::Normal,
                },
                out,
            );
        }
        Frame::InAnyObjectExpectColon if b == b':' => {
            *stack.last_mut().unwrap() = Frame::InAnyObjectReadingValue;
            let any_id = schema
                .nodes
                .iter()
                .position(|n| matches!(n, SchemaNode::Any))
                .unwrap_or(0);
            expand_expect(schema, stack, any_id, out);
        }
        Frame::InAnyObjectAfterValue => {
            if b == b'}' {
                stack.pop();
                finish_value(stack, out);
            } else if b == b',' {
                *stack.last_mut().unwrap() = Frame::InAnyObjectExpectKey;
                push_state(stack, out);
            }
        }
        _ => {}
    }
}
