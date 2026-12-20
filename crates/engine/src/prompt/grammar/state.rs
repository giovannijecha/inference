//! Incremental byte-by-byte JSON Schema automaton with bounded multi-branch
//! state for `anyOf`/`oneOf` and zero backtracking.

use super::{
    schema::{CompiledSchema, SchemaNode},
    start::start_value,
    step::{step_any_object, step_array, step_key, step_number, step_object, step_string},
};

pub(super) const MAX_BRANCHES: usize = 24;
const MAX_STACK_DEPTH: usize = 32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ObjPhase {
    Start,
    ExpectKey,
    ExpectColon(usize),
    AfterValue,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ArrPhase {
    Start,
    ExpectElem,
    AfterElem,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum StrPhase {
    Normal,
    Escape,
    Unicode(u8),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Frame {
    ExpectValue(usize),
    InObject {
        node: usize,
        seen_mask: u64,
        phase: ObjPhase,
    },
    InArray {
        item_node: usize,
        phase: ArrPhase,
    },
    InString {
        phase: StrPhase,
    },
    InKey {
        obj_node: usize,
        seen_mask: u64,
        phase: StrPhase,
        buf: Vec<u8>,
    },
    InNumber {
        integer_only: bool,
        phase: NumPhase,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    InLiteralSet {
        node: usize,
        prefix: Vec<u8>,
    },
    InAnyObjectStart,
    InAnyObjectReadingKey,
    InAnyObjectExpectColon,
    InAnyObjectReadingValue,
    InAnyObjectAfterValue,
    InAnyObjectExpectKey,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Branch {
    pub(super) stack: Vec<Frame>,
    pub(super) done: bool,
    pub(super) ws_run: u8,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct GrammarState {
    branches: Vec<Branch>,
}

pub(super) fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

pub(super) fn push_frame(mut stack: Vec<Frame>, frame: Frame, out: &mut Vec<Branch>) {
    stack.push(frame);
    out.push(Branch {
        stack,
        done: false,
        ws_run: 0,
    });
}

pub(super) fn push_ws(branch: &Branch, out: &mut Vec<Branch>) {
    if branch.ws_run == 0 {
        let mut next = branch.clone();
        next.ws_run = 1;
        out.push(next);
    }
}

impl GrammarState {
    pub(super) fn new(schema: &CompiledSchema) -> Self {
        let mut init = Vec::new();
        expand_expect(schema, Vec::new(), schema.root, &mut init);
        Self { branches: init }
    }

    pub(super) fn is_complete(&self) -> bool {
        self.branches.iter().any(|b| {
            b.done
                || matches!(
                    b.stack.as_slice(),
                    [Frame::InNumber {
                        phase: NumPhase::Zero
                            | NumPhase::IntDigits
                            | NumPhase::FracDigits
                            | NumPhase::ExpDigits,
                        ..
                    }]
                )
        })
    }

    /// True when the automaton is uniquely inside a free JSON string (normal
    /// mode, not inside an escape or constrained object key).
    pub(super) fn is_unconstrained_string(&self) -> bool {
        self.branches.len() == 1
            && matches!(
                self.branches[0].stack.last(),
                Some(Frame::InString {
                    phase: StrPhase::Normal
                })
            )
    }

    pub(super) fn advance_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        let mut next = Vec::with_capacity(self.branches.len());
        for branch in &self.branches {
            step_branch(schema, branch, b, &mut next);
            if next.len() >= MAX_BRANCHES {
                break;
            }
        }
        if next.is_empty() {
            return false;
        }
        dedup_branches(&mut next);
        self.branches = next;
        true
    }

    pub(super) fn advance_bytes(&mut self, schema: &CompiledSchema, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.advance_byte(schema, b) {
                return false;
            }
        }
        true
    }
}

fn dedup_branches(branches: &mut Vec<Branch>) {
    let mut i = 0;
    while i < branches.len() {
        let mut j = i + 1;
        while j < branches.len() {
            if branches[i] == branches[j] {
                branches.swap_remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
}

pub(super) fn expand_expect(
    schema: &CompiledSchema,
    base: Vec<Frame>,
    node_id: usize,
    out: &mut Vec<Branch>,
) {
    if out.len() >= MAX_BRANCHES || base.len() >= MAX_STACK_DEPTH {
        return;
    }
    match schema.node(node_id) {
        SchemaNode::AnyOf(ids) => {
            for &id in ids {
                expand_expect(schema, base.clone(), id, out);
            }
        }
        _ => push_frame(base, Frame::ExpectValue(node_id), out),
    }
}

pub(super) fn finish_value(mut stack: Vec<Frame>, out: &mut Vec<Branch>) {
    if stack.is_empty() {
        out.push(Branch {
            stack,
            done: true,
            ws_run: 0,
        });
        return;
    }
    match stack.last_mut().unwrap() {
        Frame::InObject { phase, .. } => *phase = ObjPhase::AfterValue,
        Frame::InArray { phase, .. } => *phase = ArrPhase::AfterElem,
        Frame::InAnyObjectReadingKey => {
            *stack.last_mut().unwrap() = Frame::InAnyObjectExpectColon;
        }
        Frame::InAnyObjectReadingValue => {
            *stack.last_mut().unwrap() = Frame::InAnyObjectAfterValue;
        }
        _ => {}
    }
    out.push(Branch {
        stack,
        done: false,
        ws_run: 0,
    });
}

pub(super) fn step_branch(schema: &CompiledSchema, branch: &Branch, b: u8, out: &mut Vec<Branch>) {
    if branch.done {
        return;
    }
    let Some(top) = branch.stack.last() else {
        return;
    };
    match top {
        Frame::ExpectValue(node_id) => {
            if is_ws(b) {
                if branch.stack.len() > 1 {
                    push_ws(branch, out);
                }
                return;
            }
            let mut base = branch.stack.clone();
            base.pop();
            start_value(schema, base, *node_id, b, out);
        }
        Frame::InLiteral { target, pos } => {
            if target.get(*pos) == Some(&b) {
                let mut stack = branch.stack.clone();
                if *pos + 1 == target.len() {
                    stack.pop();
                    finish_value(stack, out);
                } else {
                    *stack.last_mut().unwrap() = Frame::InLiteral {
                        target,
                        pos: *pos + 1,
                    };
                    out.push(Branch {
                        stack,
                        done: false,
                        ws_run: 0,
                    });
                }
            }
        }
        Frame::InLiteralSet { node, prefix } => {
            let SchemaNode::LiteralSet(variants) = schema.node(*node) else {
                return;
            };
            let mut next_prefix = prefix.clone();
            next_prefix.push(b);
            let exact = variants
                .iter()
                .any(|v| v.as_slice() == next_prefix.as_slice());
            let longer = variants
                .iter()
                .any(|v| v.len() > next_prefix.len() && v.starts_with(&next_prefix));
            if exact {
                let mut stack = branch.stack.clone();
                stack.pop();
                finish_value(stack, out);
            }
            if longer {
                let mut stack = branch.stack.clone();
                *stack.last_mut().unwrap() = Frame::InLiteralSet {
                    node: *node,
                    prefix: next_prefix,
                };
                out.push(Branch {
                    stack,
                    done: false,
                    ws_run: 0,
                });
            }
        }
        Frame::InString { phase } => step_string(branch, phase, b, out),
        Frame::InKey {
            obj_node,
            seen_mask,
            phase,
            buf,
        } => step_key(schema, branch, *obj_node, *seen_mask, phase, buf, b, out),
        Frame::InNumber {
            integer_only,
            phase,
        } => step_number(schema, branch, *integer_only, phase, b, out),
        Frame::InObject {
            node,
            seen_mask,
            phase,
        } => step_object(schema, branch, *node, *seen_mask, phase, b, out),
        Frame::InArray { item_node, phase } => {
            step_array(schema, branch, *item_node, phase, b, out)
        }
        Frame::InAnyObjectStart
        | Frame::InAnyObjectReadingKey
        | Frame::InAnyObjectReadingValue
        | Frame::InAnyObjectAfterValue
        | Frame::InAnyObjectExpectColon
        | Frame::InAnyObjectExpectKey => step_any_object(schema, branch, b, out),
    }
}
