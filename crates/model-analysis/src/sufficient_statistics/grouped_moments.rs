//! Centred summaries for grouped squared residuals and Gaussian likelihoods.

use super::grouped::{factor, fixed_indices, gather_parts};
use super::multivariate::{entry, shared, vector};
use super::runtime_partition::size as vector_size;
use super::{Expr, Factor, Reducer, map, materialize, num, op, resolve};
use flatppl_core::{Module, NodeId, ScalarType};

/// Sum over the original labels. Scatter has the same index origin and
/// bounds checks as the gather in the score, including repeated labels.
struct Groups {
    groups: u32,
    indices: NodeId,
    origin: i64,
}

// The correction pass needs at least three reliable bits per f32
// scatter. Beyond eight passes direct evaluation is preferable.
const MAX_ROWS: u32 = 1 << 21;

impl Groups {
    fn sum(&self, x: Expr) -> Expr {
        op(
            if self.origin == 0 {
                "scatter0"
            } else {
                "scatter"
            },
            [
                x,
                Expr::Integer(self.groups.into()),
                Expr::Node(self.indices),
            ],
        )
    }

    fn rows(&self, x: Expr) -> Expr {
        op(
            if self.origin == 0 { "get0" } else { "get" },
            [x, Expr::Node(self.indices)],
        )
    }

    fn key(&self, m: &mut Module) -> [NodeId; 3] {
        [
            self.indices,
            materialize(m, Expr::Integer(self.groups.into())),
            materialize(m, Expr::Integer(self.origin)),
        ]
    }

    fn counts(&self, m: &mut Module, r: &mut Reducer, n: u32) -> Expr {
        let key = self.key(m);
        r.summary_for(
            m,
            &key,
            "runtime_group_counts",
            self.sum(op("fill", [Expr::Integer(1), Expr::Integer(n.into())])),
        )
    }

    /// Keep a residual mean relative to a representable centre. Computing
    /// the second moment from raw squared data loses small within-group spreads.
    /// Use a unit denominator for empty groups, including holes in the labels.
    fn center(&self, m: &mut Module, data: Expr, counts: Expr, rows: u32) -> (Expr, Expr, Expr) {
        // Divide after the scatter. Otherwise a backend can add each tiny
        // correction straight to the old centre and lose the entire update.
        let empty = map("iszero", [counts.clone()]);
        let n = shared(m, map("ifelse", [empty, Expr::Integer(1), counts]));
        let average = |x| map("divide", [self.sum(x), n.clone()]);
        let shift = |center| map("sub", [data.clone(), self.rows(center)]);
        let mut center = shared(m, average(data.clone()));
        // In the worst case every row hits one bin. A sequential f32 sum
        // loses up to rows * 2^-24 of the scale at each refinement.
        let bits = 24 - rows.ilog2();
        for _ in 1..24u32.div_ceil(bits) {
            let update = average(shift(center.clone()));
            center = shared(m, op("add", [center, update]));
        }
        let residual = shared(m, shift(center.clone()));
        let offset = shared(m, average(residual.clone()));
        let centered = shared(m, map("sub", [residual, self.rows(offset.clone())]));
        (center, offset, centered)
    }
}

pub(super) fn squares(
    r: &mut Reducer,
    m: &mut Module,
    observed: NodeId,
    location: NodeId,
    count: u32,
) -> Option<Expr> {
    let (mu, indices, origin) = gather_parts(m, location, r)?;
    let groups = vector_size(m, mu, ScalarType::Real)?;
    if count > MAX_ROWS
        || groups == 0
        || 3 * u64::from(groups) >= u64::from(count)
        || vector_size(m, indices, ScalarType::Integer)? != count
        || vector_size(m, observed, ScalarType::Real)? != count
        || !r.data_only(m, indices)
        || !r.data_only(m, observed)
        || r.data_only(m, mu)
    {
        return None;
    }
    let (lo, hi) = parameter_range(m, observed, r)?;
    if lo.abs().max(hi.abs()).powi(2) * f64::from(count) > f64::from(f32::MAX) / 16.0 {
        return None;
    }
    let partition = Groups {
        groups,
        indices,
        origin,
    };
    let n = partition.counts(m, r, count);
    let (center, offset, centered) = partition.center(m, Expr::Node(observed), n.clone(), count);
    let [index, size, base] = partition.key(m);
    let key = [observed, index, size, base];
    let spread = r.summary_for(
        m,
        &key,
        "within_group_squares",
        super::multivariate::dot(centered.clone(), centered),
    );
    let center = r.summary_for(m, &key, "group_center", center);
    let offset = r.summary_for(m, &key, "group_offset", offset);
    let delta = map("sub", [map("sub", [Expr::Node(mu), center]), offset]);
    let delta = shared(
        m,
        map("ifelse", [map("iszero", [n.clone()]), num(0.), delta]),
    );
    let between = op("sum", [map("mul", [n, map("mul", [delta.clone(), delta])])]);
    Some(op("add", [spread, between]))
}

fn parameter_range(m: &Module, id: NodeId, r: &Reducer) -> Option<(f64, f64)> {
    let (lo, hi) = super::regression::bounds(m, id, r)?;
    [lo, hi]
        .iter()
        .all(|x| (*x as f32).is_finite())
        .then_some((lo, hi))
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    if !r.preparing {
        return None;
    }
    let f = factor(m, id, r)?;
    reduce_factor(r, m, &f)
}

pub(super) fn reduce_factor(r: &mut Reducer, m: &mut Module, f: &super::Factor) -> Option<NodeId> {
    if !r.preparing {
        return None;
    }
    let logarithmic = match m.resolve(f.constructor) {
        "Normal" => false,
        "LogNormal" => true,
        _ => return None,
    };
    let count = vector_size(m, f.observed, ScalarType::Real)?;
    if count < 2 || !r.data_only(m, f.observed) {
        return None;
    }
    let mut partition = None;
    let mut parameters = Vec::new();
    for &(name, value) in &f.parameters {
        if let Some(scalar) = r.scalar(m, value) {
            parameters.push((name, scalar));
            continue;
        }
        let (array, indices, origin) = gather_parts(m, value, r)?;
        let groups = vector_size(m, array, ScalarType::Real)?;
        let key = (resolve(m, indices, &r.boundary), origin, groups);
        if partition.is_some_and(|previous: (NodeId, i64, u32)| {
            previous.1 != origin
                || previous.2 != groups
                || r.data_key(m, previous.0) != r.data_key(m, key.0)
        }) || vector_size(m, indices, ScalarType::Integer)? != count
            || !r.data_only(m, indices)
            || fixed_indices(m, indices, r).is_some()
        {
            return None;
        }
        partition = Some(key);
        parameters.push((name, array));
    }
    let (indices, origin, groups) = partition?;
    if groups == 0 || groups >= count || count > MAX_ROWS {
        return None;
    }
    let mu = parameters
        .iter()
        .position(|(name, ..)| m.resolve(*name) == "mu")?;
    let sigma = parameters
        .iter()
        .position(|(name, ..)| m.resolve(*name) == "sigma")?;
    let (a, b) = parameter_range(m, f.observed, r)?;
    let (a, b) = if logarithmic {
        if a <= 0.0 || (a as f32) < f32::MIN_POSITIVE {
            return None;
        }
        (a.ln(), b.ln())
    } else {
        (a, b)
    };
    let (u, v) = parameter_range(m, parameters[mu].1, r)?;
    let (lo, hi) = parameter_range(m, parameters[sigma].1, r)?;
    let magnitude = a.abs().max(b.abs());
    let difference = 2.0 * magnitude + u.abs().max(v.abs());
    let residual = difference / lo;
    let minimum_square = (lo as f32) * (lo as f32);
    let maximum_square = (hi as f32) * (hi as f32);
    // A margin covers sums, centered cross terms and both precisions. Merely
    // finite intervals do not prevent inf-inf in an anchored quadratic.
    if lo <= 0.0
        || (lo as f32) < f32::MIN_POSITIVE
        || !(hi as f32).is_finite()
        || 2.0 * magnitude * f64::from(count) > f64::from(f32::MAX) / 4.0
        || minimum_square < f32::MIN_POSITIVE * 128.0
        || maximum_square > f32::MAX / 128.0
        || !residual.is_finite()
        || f64::from(count) * residual * residual > f64::from(f32::MAX) / 128.0
        || f64::from(count) * (1.0 + residual * residual) / lo > f64::from(f32::MAX) / 128.0
        || f64::from(count) * difference * (1.0 + residual) > f64::from(f32::MAX) / 128.0
    {
        return None;
    }
    let partition = Groups {
        groups,
        indices,
        origin,
    };
    let [_, size, base] = partition.key(m);
    let counts = partition.counts(m, r, count);
    let x = Expr::Node(f.observed);
    let valid = if logarithmic {
        map(
            "land",
            [
                map("isfinite", [x.clone()]),
                map("gt", [x.clone(), num(0.0)]),
            ],
        )
    } else {
        map("isfinite", [x.clone()])
    };
    let all_valid = r.summary(
        m,
        f.observed,
        if logarithmic {
            "all_positive_finite"
        } else {
            "all_finite"
        },
        op("lall", [valid.clone()]),
    );
    let safe = shared(
        m,
        map(
            "ifelse",
            [valid, x.clone(), num(if logarithmic { 1.0 } else { 0.0 })],
        ),
    );
    let y = if logarithmic {
        shared(m, map("log", [safe]))
    } else {
        safe
    };
    let (center, offset, residual) = partition.center(m, y.clone(), counts.clone(), count);
    // The bound depends only on the observations, so different live scale
    // parameters may share the same summary. Scale before squaring.
    let scale = magnitude.max(f64::from(f32::MIN_POSITIVE));
    let scaled = shared(m, map("divide", [residual, num(scale)]));
    let spread = partition.sum(map("mul", [scaled.clone(), scaled]));
    let extra = if logarithmic {
        op("sum", [y])
    } else {
        op("minimum", [x])
    };
    let moments = r.summary_for(
        m,
        &[f.observed, indices, size, base],
        if logarithmic {
            "runtime_log_normal_moments"
        } else {
            "runtime_normal_moments"
        },
        op(
            "colstack",
            [vector([
                center,
                offset,
                spread,
                op("fill", [extra, Expr::Node(size)]),
            ])],
        ),
    );
    // Zip scalar components directly. Holding the matrix in a singleton
    // array would require differentiating an array of matrices.
    let column = |j| {
        op(
            "get",
            [moments.clone(), Expr::Constant("all"), Expr::Integer(j)],
        )
    };
    let empty = shared(m, map("iszero", [counts.clone()]));
    let select = |i: usize, fallback| {
        map(
            "ifelse",
            [empty.clone(), num(fallback), Expr::Node(parameters[i].1)],
        )
    };
    let safe_mu = shared(m, select(mu, 0.0));
    let safe_sigma = shared(m, select(sigma, 1.0));
    let delta = map("sub", [map("sub", [safe_mu, column(1)]), column(2)]);
    let normal = Factor {
        constructor: m.intern("Normal"),
        parameters: vec![],
        observed: f.observed,
    };
    let selected = [
        (parameters[mu].0, materialize(m, Expr::Local)),
        (parameters[sigma].0, materialize(m, Expr::Held(0))),
    ];
    let anchor = Expr::Cells(
        Box::new(r.anchor(m, &normal, &selected, num(0.0))),
        Box::new(delta),
        vec![safe_sigma.clone()],
    );
    let ratio = shared(m, map("divide", [num(scale), safe_sigma]));
    let spread = map("mul", [map("mul", [ratio.clone(), ratio]), column(3)]);
    let terms = map(
        "sub",
        [map("mul", [counts, anchor]), map("mul", [num(0.5), spread])],
    );
    let result = op("sum", [terms]);
    let extra = entry(moments, 0, 3);
    let result = if logarithmic {
        op("sub", [result, extra.clone()])
    } else {
        result
    };
    let result = op(
        "ifelse",
        [all_valid, result, op("neg", [Expr::Constant("inf")])],
    );
    let result = if logarithmic {
        result
    } else {
        op("ifelse", [op("isnan", [extra.clone()]), extra, result])
    };
    r.count += 1;
    r.rule = Some(("runtime grouped Gaussian moments", None));
    Some(materialize(m, result))
}
