//! Initial byte dispatch for JSON Schema value transitions.

use super::{
    schema::{CompiledSchema, SchemaNode},
    state::{ArrPhase, Branch, Frame, NumPhase, ObjPhase, StrPhase, finish_value, push_frame},
};

pub(super) fn start_value(
    schema: &CompiledSchema,
    base: Vec<Frame>,
    node_id: usize,
    b: u8,
    out: &mut Vec<Branch>,
) {
    match schema.node(node_id) {
        SchemaNode::Null if b == b'n' => {
            push_frame(
                base,
                Frame::InLiteral {
                    target: b"null",
                    pos: 1,
                },
                out,
            );
        }
        SchemaNode::Bool if b == b't' => {
            push_frame(
                base,
                Frame::InLiteral {
                    target: b"true",
                    pos: 1,
                },
                out,
            );
        }
        SchemaNode::Bool if b == b'f' => {
            push_frame(
                base,
                Frame::InLiteral {
                    target: b"false",
                    pos: 1,
                },
                out,
            );
        }
        SchemaNode::Integer | SchemaNode::Number => {
            let integer_only = matches!(schema.node(node_id), SchemaNode::Integer);
            let phase = match b {
                b'-' => Some(NumPhase::AfterMinus),
                b'0' => Some(NumPhase::Zero),
                b'1'..=b'9' => Some(NumPhase::IntDigits),
                _ => None,
            };
            if let Some(phase) = phase {
                push_frame(
                    base,
                    Frame::InNumber {
                        integer_only,
                        phase,
                    },
                    out,
                );
            }
        }
        SchemaNode::String if b == b'"' => {
            push_frame(
                base,
                Frame::InString {
                    phase: StrPhase::Normal,
                },
                out,
            );
        }
        SchemaNode::LiteralSet(variants) => {
            let prefix = vec![b];
            if variants.iter().any(|v| v.as_slice() == prefix.as_slice()) {
                finish_value(base.clone(), out);
            }
            if variants
                .iter()
                .any(|v| v.len() > 1 && v.starts_with(&prefix))
            {
                push_frame(
                    base,
                    Frame::InLiteralSet {
                        node: node_id,
                        prefix,
                    },
                    out,
                );
            }
        }
        SchemaNode::Array { items } if b == b'[' => {
            push_frame(
                base,
                Frame::InArray {
                    item_node: *items,
                    phase: ArrPhase::Start,
                },
                out,
            );
        }
        SchemaNode::Object(_) if b == b'{' => {
            push_frame(
                base,
                Frame::InObject {
                    node: node_id,
                    seen_mask: 0,
                    phase: ObjPhase::Start,
                },
                out,
            );
        }
        SchemaNode::Any => start_any(base, node_id, b, out),
        SchemaNode::AnyOf(ids) => {
            for &id in ids {
                start_value(schema, base.clone(), id, b, out);
            }
        }
        _ => {}
    }
}

fn start_any(base: Vec<Frame>, node_id: usize, b: u8, out: &mut Vec<Branch>) {
    match b {
        b'n' => push_frame(
            base,
            Frame::InLiteral {
                target: b"null",
                pos: 1,
            },
            out,
        ),
        b't' => push_frame(
            base,
            Frame::InLiteral {
                target: b"true",
                pos: 1,
            },
            out,
        ),
        b'f' => push_frame(
            base,
            Frame::InLiteral {
                target: b"false",
                pos: 1,
            },
            out,
        ),
        b'"' => push_frame(
            base,
            Frame::InString {
                phase: StrPhase::Normal,
            },
            out,
        ),
        b'-' | b'0'..=b'9' => {
            let phase = match b {
                b'-' => NumPhase::AfterMinus,
                b'0' => NumPhase::Zero,
                _ => NumPhase::IntDigits,
            };
            push_frame(
                base,
                Frame::InNumber {
                    integer_only: false,
                    phase,
                },
                out,
            );
        }
        b'[' => push_frame(
            base,
            Frame::InArray {
                item_node: node_id,
                phase: ArrPhase::Start,
            },
            out,
        ),
        b'{' => push_frame(base, Frame::InAnyObjectStart, out),
        _ => {}
    }
}
