//! Bounded JSON Schema compiler for constrained token generation.

use std::collections::BTreeMap;

use crate::json::{self, Value};

use crate::{Error, Result};

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_SCHEMA_NODES: usize = 256;
const MAX_PROPERTIES: usize = 64;
const MAX_ENUM_VALUES: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct ObjectSpec {
    pub(super) properties: Vec<(String, usize)>,
    pub(super) required_mask: u64,
    /// `None` forbids additional properties; `Some(node_id)` validates them.
    pub(super) additional: Option<usize>,
}

#[derive(Clone, Debug)]
pub(super) enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String,
    /// Exact canonical JSON encodings accepted for `const` or `enum`.
    LiteralSet(Vec<Vec<u8>>),
    Array {
        items: usize,
    },
    Object(ObjectSpec),
    AnyOf(Vec<usize>),
}

/// Validated, flat-arena JSON Schema ready for incremental byte validation.
#[derive(Clone, Debug)]
pub struct CompiledSchema {
    pub(super) nodes: Vec<SchemaNode>,
    pub(super) root: usize,
}

impl CompiledSchema {
    /// Any valid JSON object (`response_format: {"type": "json_object"}`).
    pub fn any_json_object() -> Self {
        let nodes = vec![
            SchemaNode::Any,
            SchemaNode::Object(ObjectSpec {
                properties: Vec::new(),
                required_mask: 0,
                additional: Some(0),
            }),
        ];
        Self { nodes, root: 1 }
    }

    /// Parses and compiles an untrusted JSON Schema document.
    pub fn from_json_str(schema_json: &str) -> Result<Self> {
        let doc = json::parse(schema_json)
            .map_err(|e| Error::invalid(format!("invalid JSON schema: {e}")))?;
        Self::from_value(&doc)
    }

    /// Compiles an already-parsed JSON Schema object.
    pub fn from_value(doc: &Value<'_>) -> Result<Self> {
        let mut compiler = Compiler {
            nodes: Vec::new(),
            defs: BTreeMap::new(),
        };
        if let Some(obj) = doc.as_object() {
            for key in ["$defs", "definitions"] {
                if let Some(map) = obj.get(key).and_then(Value::as_object) {
                    for (name, def_val) in map {
                        let id = compiler.compile(def_val, 1)?;
                        compiler.defs.insert(format!("#/{key}/{name}"), id);
                    }
                }
            }
        }
        let root = compiler.compile(doc, 0)?;
        Ok(Self {
            nodes: compiler.nodes,
            root,
        })
    }

    pub(super) fn node(&self, id: usize) -> &SchemaNode {
        &self.nodes[id]
    }
}

struct Compiler {
    nodes: Vec<SchemaNode>,
    defs: BTreeMap<String, usize>,
}

impl Compiler {
    fn push(&mut self, node: SchemaNode) -> Result<usize> {
        if self.nodes.len() >= MAX_SCHEMA_NODES {
            return Err(Error::invalid("JSON schema exceeds maximum node limit"));
        }
        let id = self.nodes.len();
        self.nodes.push(node);
        Ok(id)
    }

    fn compile(&mut self, value: &Value<'_>, depth: usize) -> Result<usize> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(Error::invalid("JSON schema exceeds maximum nesting depth"));
        }
        if let Some(b) = value.as_bool() {
            return if b {
                self.push(SchemaNode::Any)
            } else {
                Err(Error::invalid("false JSON schema is unsatisfiable"))
            };
        }
        let obj = value
            .as_object()
            .ok_or_else(|| Error::invalid("JSON schema must be an object"))?;

        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
            return self.defs.get(ref_str).copied().ok_or_else(|| {
                Error::unsupported(format!("unresolved JSON schema $ref {ref_str}"))
            });
        }

        if let Some(cval) = obj.get("const") {
            let encoded = serialize_canonical(cval)?;
            return self.push(SchemaNode::LiteralSet(vec![encoded.into_bytes()]));
        }

        if let Some(enum_val) = obj.get("enum") {
            let items = enum_val
                .as_array()
                .ok_or_else(|| Error::invalid("JSON schema enum must be an array"))?;
            if items.is_empty() || items.len() > MAX_ENUM_VALUES {
                return Err(Error::invalid("JSON schema enum size out of bounds"));
            }
            let mut set = Vec::with_capacity(items.len());
            for item in items {
                set.push(serialize_canonical(item)?.into_bytes());
            }
            return self.push(SchemaNode::LiteralSet(set));
        }

        for combinator in ["anyOf", "oneOf"] {
            if let Some(variants) = obj.get(combinator) {
                let arr = variants
                    .as_array()
                    .ok_or_else(|| Error::invalid(format!("{combinator} must be an array")))?;
                if arr.is_empty() || arr.len() > 16 {
                    return Err(Error::invalid(format!(
                        "{combinator} must contain 1..=16 branches"
                    )));
                }
                let mut ids = Vec::with_capacity(arr.len());
                for v in arr {
                    ids.push(self.compile(v, depth + 1)?);
                }
                return self.push(SchemaNode::AnyOf(ids));
            }
        }

        if let Some(type_val) = obj.get("type") {
            if let Some(arr) = type_val.as_array() {
                if arr.is_empty() || arr.len() > 8 {
                    return Err(Error::invalid("type array length out of bounds"));
                }
                let mut ids = Vec::with_capacity(arr.len());
                for item in arr {
                    let t = item
                        .as_str()
                        .ok_or_else(|| Error::invalid("type array entries must be strings"))?;
                    ids.push(self.compile_typed(t, obj, depth)?);
                }
                return self.push(SchemaNode::AnyOf(ids));
            }
            let t = type_val
                .as_str()
                .ok_or_else(|| Error::invalid("JSON schema type must be string or array"))?;
            return self.compile_typed(t, obj, depth);
        }

        if obj.contains_key("properties") || obj.contains_key("required") {
            return self.compile_object(obj, depth);
        }
        if obj.contains_key("items") {
            return self.compile_array(obj, depth);
        }
        self.push(SchemaNode::Any)
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &BTreeMap<String, Value<'_>>,
        depth: usize,
    ) -> Result<usize> {
        match ty {
            "null" => self.push(SchemaNode::Null),
            "boolean" => self.push(SchemaNode::Bool),
            "integer" => self.push(SchemaNode::Integer),
            "number" => self.push(SchemaNode::Number),
            "string" => self.push(SchemaNode::String),
            "array" => self.compile_array(obj, depth),
            "object" => self.compile_object(obj, depth),
            other => Err(Error::unsupported(format!(
                "unsupported JSON schema type {other:?}"
            ))),
        }
    }

    fn compile_array(&mut self, obj: &BTreeMap<String, Value<'_>>, depth: usize) -> Result<usize> {
        let items = match obj.get("items") {
            Some(schema) => self.compile(schema, depth + 1)?,
            None => self.push(SchemaNode::Any)?,
        };
        self.push(SchemaNode::Array { items })
    }

    fn compile_object(&mut self, obj: &BTreeMap<String, Value<'_>>, depth: usize) -> Result<usize> {
        let mut properties = Vec::new();
        if let Some(props_val) = obj.get("properties") {
            let props_map = props_val
                .as_object()
                .ok_or_else(|| Error::invalid("JSON schema properties must be an object"))?;
            if props_map.len() > MAX_PROPERTIES {
                return Err(Error::invalid("JSON schema exceeds 64 object properties"));
            }
            for (name, prop_schema) in props_map {
                let id = self.compile(prop_schema, depth + 1)?;
                properties.push((name.clone(), id));
            }
        }
        let mut required_mask = 0u64;
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val
                .as_array()
                .ok_or_else(|| Error::invalid("JSON schema required must be an array"))?;
            for item in req_arr {
                let req_name = item
                    .as_str()
                    .ok_or_else(|| Error::invalid("required entries must be strings"))?;
                let idx = properties
                    .iter()
                    .position(|(k, _)| k == req_name)
                    .ok_or_else(|| {
                        Error::invalid(format!(
                            "required property {req_name:?} not declared in properties"
                        ))
                    })?;
                required_mask |= 1u64 << idx;
            }
        }
        let additional = match obj.get("additionalProperties") {
            None => Some(self.push(SchemaNode::Any)?),
            Some(Value::Bool(true)) => Some(self.push(SchemaNode::Any)?),
            Some(Value::Bool(false)) => None,
            Some(other) => Some(self.compile(other, depth + 1)?),
        };
        self.push(SchemaNode::Object(ObjectSpec {
            properties,
            required_mask,
            additional,
        }))
    }
}

pub(crate) fn serialize_canonical(val: &Value<'_>) -> Result<String> {
    let mut out = String::new();
    write_canonical(val, &mut out)?;
    Ok(out)
}

fn write_canonical(val: &Value<'_>, out: &mut String) -> Result<()> {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(raw) => out.push_str(raw),
        Value::String(s) => out.push_str(&json::quote(s)),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json::quote(k));
                out.push(':');
                write_canonical(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}
