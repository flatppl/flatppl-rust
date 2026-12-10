//! Value numbering of a finished function body.
//!
//! It runs after every lowering decision. A one-line pure operation that repeats an
//! earlier one in the same region, with the same operands, attributes and result type,
//! is dropped and its uses read the earlier value. Regions are never crossed, so no work
//! moves into or out of a loop or a branch, and the body never grows.

use std::collections::HashMap;

use super::packing::ssa_uses;

/// Operations without effects whose result depends only on their operands and attributes.
const PURE: &[&str] = &[
    "abs",
    "add",
    "and",
    "atan2",
    "bitcast_convert",
    "broadcast_in_dim",
    "cbrt",
    "ceil",
    "cholesky",
    "clamp",
    "compare",
    "complex",
    "concatenate",
    "constant",
    "convert",
    "cosine",
    "count_leading_zeros",
    "divide",
    "dot",
    "dot_general",
    "dynamic_slice",
    "dynamic_update_slice",
    "exponential",
    "exponential_minus_one",
    "floor",
    "gather",
    "imag",
    "iota",
    "is_finite",
    "log",
    "log_plus_one",
    "logistic",
    "maximum",
    "minimum",
    "multiply",
    "negate",
    "not",
    "or",
    "pad",
    "popcnt",
    "power",
    "real",
    "reduce",
    "remainder",
    "reshape",
    "reverse",
    "round_nearest_afz",
    "round_nearest_even",
    "rsqrt",
    "select",
    "shift_left",
    "shift_right_arithmetic",
    "shift_right_logical",
    "sign",
    "sine",
    "slice",
    "sqrt",
    "subtract",
    "tan",
    "tanh",
    "transpose",
    "triangular_solve",
    "xor",
];

/// The body with repeated pure operations removed, and the map from each removed result
/// to the result that replaces it.
pub(super) fn number(body: &str) -> (String, HashMap<String, String>) {
    let mut text = body.to_owned();
    let mut renamed = HashMap::new();
    // Merging two operations can make their users equal; repeat until nothing merges.
    loop {
        let (next, merged) = pass(&text);
        if merged.is_empty() {
            return (text, renamed);
        }
        for target in renamed.values_mut() {
            if let Some(next) = merged.get(target) {
                *target = next.clone();
            }
        }
        renamed.extend(merged);
        text = next;
    }
}

fn pass(body: &str) -> (String, HashMap<String, String>) {
    let mut merged: HashMap<String, String> = HashMap::new();
    let mut seen: HashMap<(usize, String), String> = HashMap::new();
    let mut regions = vec![0_usize];
    let mut next_region = 0;
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        let line = rename(line, &merged);
        let region = *regions.last().unwrap_or(&0);
        let opens = line.matches('{').count();
        let closes = line.matches('}').count();
        let mut keep = true;
        if opens == closes
            && let Some((result, rhs)) = definition(&line)
            && pure(rhs)
        {
            let key = (region, rhs.to_owned());
            match seen.get(&key) {
                Some(first) => {
                    merged.insert(result.to_owned(), first.clone());
                    keep = false;
                }
                None => {
                    seen.insert(key, result.to_owned());
                }
            }
        }
        for c in line.chars() {
            match c {
                '{' => {
                    next_region += 1;
                    regions.push(next_region);
                }
                '}' if regions.len() > 1 => {
                    regions.pop();
                }
                _ => {}
            }
        }
        if keep {
            out.push_str(&line);
            out.push('\n');
        }
    }
    (out, merged)
}

/// `(result, rhs)` of a single-result definition `%x = rhs`.
fn definition(line: &str) -> Option<(&str, &str)> {
    let (result, rhs) = line.trim().split_once(" = ")?;
    let name = result.strip_prefix('%')?;
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then_some((result, rhs))
}

fn pure(rhs: &str) -> bool {
    let op = rhs.trim_start_matches('"');
    let Some(op) = op.strip_prefix("stablehlo.") else {
        return false;
    };
    let name: String = op
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    PURE.contains(&name.as_str())
}

/// `line` with every use of a merged result renamed; the defined result keeps its name.
fn rename(line: &str, merged: &HashMap<String, String>) -> String {
    if merged.is_empty() {
        return line.to_owned();
    }
    let skip = line
        .trim_start()
        .split_once(" = ")
        .map(|(result, _)| line.len() - line.trim_start().len() + result.len())
        .unwrap_or(0);
    let mut out = String::with_capacity(line.len());
    let mut last = 0;
    for (start, name) in ssa_uses(line) {
        if start < skip {
            continue;
        }
        if let Some(target) = merged.get(name) {
            out.push_str(&line[last..start]);
            out.push_str(target);
            last = start + name.len();
        }
    }
    out.push_str(&line[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::number;

    #[test]
    fn merges_repeats_to_a_fixed_point_within_a_region() {
        let body = "\
%1 = stablehlo.slice %0 [0:2] : (tensor<4xf64>) -> tensor<2xf64>
%2 = stablehlo.slice %0 [0:2] : (tensor<4xf64>) -> tensor<2xf64>
%3 = stablehlo.exponential %1 : tensor<2xf64>
%4 = stablehlo.exponential %2 : tensor<2xf64>
%5 = stablehlo.add %3, %4 : tensor<2xf64>
";
        let (text, renamed) = number(body);
        assert_eq!(
            text,
            "\
%1 = stablehlo.slice %0 [0:2] : (tensor<4xf64>) -> tensor<2xf64>
%3 = stablehlo.exponential %1 : tensor<2xf64>
%5 = stablehlo.add %3, %3 : tensor<2xf64>
"
        );
        assert_eq!(renamed["%4"], "%3");
        assert_eq!(renamed["%2"], "%1");
    }

    #[test]
    fn never_merges_across_a_region_boundary() {
        let body = "\
%1 = stablehlo.exponential %0 : tensor<f64>
%2:2 = stablehlo.while(%a = %1, %b = %0) : tensor<f64>, tensor<f64>
cond {
  %3 = stablehlo.exponential %0 : tensor<f64>
  %4 = stablehlo.compare LT, %3, %a : (tensor<f64>, tensor<f64>) -> tensor<i1>
  stablehlo.return %4 : tensor<i1>
} do {
  %5 = stablehlo.exponential %0 : tensor<f64>
  stablehlo.return %5, %b : tensor<f64>, tensor<f64>
}
%6 = stablehlo.exponential %0 : tensor<f64>
";
        let (text, renamed) = number(body);
        assert_eq!(renamed.len(), 1);
        assert_eq!(renamed["%6"], "%1");
        assert!(text.contains("%3 = stablehlo.exponential"));
        assert!(text.contains("%5 = stablehlo.exponential"));
        assert!(!text.contains("%6 ="));
    }

    #[test]
    fn keeps_effects_and_multi_line_operations() {
        let body = "\
%1, %2 = stablehlo.rng_bit_generator %0, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
%3 = stablehlo.custom_call @f(%0) : (tensor<2xui64>) -> tensor<f64>
%4 = stablehlo.custom_call @f(%0) : (tensor<2xui64>) -> tensor<f64>
";
        let (text, renamed) = number(body);
        assert!(renamed.is_empty());
        assert_eq!(text, body);
    }
}
