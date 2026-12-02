//! Select the native HS3 dialect before applying its schema.
use crate::{Error, Result};
use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

pub(crate) enum Version {
    Legacy,
    V03,
}

pub(crate) fn version(document: &Value) -> Result<Version> {
    let v = document
        .pointer("/metadata/hs3_version")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::Unsupported("metadata.hs3_version must be a version string".into())
        })?;
    let fields: Vec<_> = v.split('.').collect();
    if fields.iter().any(|s| {
        s.is_empty()
            || !s.bytes().all(|c| c.is_ascii_digit())
            || (s.len() > 1 && s.starts_with('0'))
    }) {
        return Err(Error::Unsupported(format!(
            "invalid metadata.hs3_version `{v}`"
        )));
    }
    match fields.as_slice() {
        ["0", "3"] => Ok(Version::V03),
        ["0", "0" | "1" | "2"] | ["0", "0" | "1" | "2", _] => Ok(Version::Legacy),
        _ => Err(Error::Unsupported(format!("unsupported HS3 version `{v}`"))),
    }
}

/// serde_json::Value normally keeps the last member when a name occurs twice.
pub(crate) fn parse(text: &str) -> Result<Value> {
    Ok(serde_json::from_str::<UniqueValue>(text)?.0)
}

struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        d.deserialize_any(UniqueVisitor).map(UniqueValue)
    }
}

struct UniqueVisitor;
impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = Value;
    fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("a JSON value")
    }
    fn visit_unit<E>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("HS3 numbers must be finite"))
    }
    fn visit_str<E>(self, v: &str) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E>(self, v: String) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(UniqueValue(v)) = seq.next_element()? {
            values.push(v);
        }
        Ok(Value::Array(values))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(A::Error::custom(format!("duplicate JSON member `{key}`")));
            }
            values.insert(key, map.next_value::<UniqueValue>()?.0);
        }
        Ok(Value::Object(values))
    }
}
