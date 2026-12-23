//! Canonical identities for resolved, unoptimised FlatPPL computations.
//! Literal spans refer to the caller's original module text. Hosts keep
//! supplied values and inference settings outside this graph.
mod canonical;
mod cbor;

use canonical::Row;
pub use canonical::{Encoding, Port, digest_bytes};
use flatppl_core::{
    BuiltinId, Call, CallHead, Inputs, Module, NamedKind, Node, NodeId, Ref, RefNs, Scalar, Symbol,
    Type, calling, graph,
};
use flatppl_infer::ModuleBundle;
use std::collections::{HashMap, HashSet};

type Key = (usize, NodeId);

struct Instance<'a> {
    path: &'a str,
    module: &'a Module,
    source: &'a str,
    assignments: HashMap<Symbol, Key>,
}

pub struct Graph<'a> {
    bundle: &'a ModuleBundle,
    sources: &'a HashMap<String, String>,
    modules: Vec<Instance<'a>>,
    imports: HashMap<Key, usize>,
    ids: HashMap<Key, usize>,
    bound: HashMap<Key, usize>,
    active: HashSet<Key>,
    locals: Vec<Vec<Symbol>>,
    axes: Vec<HashMap<Symbol, usize>>,
    rows: Vec<Row>,
}

impl Row {
    fn plain(op: &str, children: Vec<usize>) -> Self {
        let mut header = Vec::new();
        cbor::array(&mut header, 2);
        cbor::text(&mut header, op);
        cbor::array(&mut header, children.len());
        Self {
            header,
            children,
            ..Self::default()
        }
    }
}

impl<'a> Graph<'a> {
    pub fn new(
        module: &'a Module,
        source: &'a str,
        bundle: &'a ModuleBundle,
        sources: &'a HashMap<String, String>,
    ) -> Self {
        Self {
            bundle,
            sources,
            modules: vec![Instance {
                path: bundle.root(),
                module,
                source,
                assignments: HashMap::new(),
            }],
            imports: HashMap::new(),
            bound: HashMap::new(),
            ids: HashMap::new(),
            active: HashSet::new(),
            locals: Vec::new(),
            axes: Vec::new(),
            rows: Vec::new(),
        }
    }

    pub fn target(&mut self, names: &[&str]) -> Result<Encoding, String> {
        let m = self.modules[0].module;
        let mut roots = vec![];
        for name in names {
            let b = m
                .symbol(name)
                .and_then(|s| m.binding_by_name(s))
                .ok_or_else(|| format!("unknown binding {name}"))?;
            roots.push(self.root(m.binding(b).rhs)?);
        }
        Ok(canonical::target(&self.rows, &roots))
    }

    pub fn model(mut self) -> Result<Encoding, String> {
        let m = self.modules[0].module;
        for (_, b) in m.bindings() {
            if matches!(
                m.node(graph::resolve_ref(m, b.rhs).0),
                Node::Call(Call {
                    head: CallHead::Builtin(BuiltinId::LoadModule | BuiltinId::StandardModule),
                    ..
                })
            ) {
                continue;
            }
            self.root(b.rhs)?;
        }
        canonical::model(&self.rows)
    }

    // An alias at a root selects its referent. Only a literal used as an
    // operand needs the extra boundary distinguishing it from inline data.
    fn root(&mut self, id: NodeId) -> Result<usize, String> {
        let mut key = (0, id);
        let mut seen = HashSet::new();
        loop {
            let m = self.modules[key.0].module;
            if let Node::Ref(r) = m.node(key.1)
                && m.member_of(key.1).is_none()
            {
                if !seen.insert(key) {
                    return Err("cyclic alias".into());
                }
                key = self.binding(key.0, *r)?;
            } else {
                return self.visit(key);
            }
        }
    }

    fn import(&mut self, owner: usize, name: Symbol) -> Result<usize, String> {
        let m = self.modules[owner].module;
        let binding = m.alias_target(name).ok_or("missing import")?;
        let root = m.binding(binding).rhs;
        if let Some(&instance) = self.imports.get(&(owner, root)) {
            return Ok(instance);
        }
        let call =
            graph::expect_call(m, root, BuiltinId::LoadModule).ok_or("unresolved module member")?;
        let path = flatppl_infer::module_source(m, call).ok_or("missing module path")?;
        let path = self
            .bundle
            .identity_of(self.modules[owner].path, path)
            .ok_or("unresolved module")?;
        let module = self.bundle.get_by_id(path).ok_or("missing module")?;
        let source = self.sources.get(path).ok_or("missing imported source")?;
        let mut assignments = HashMap::new();
        for arg in &call.named {
            let dest = module
                .symbol(m.resolve(arg.name))
                .ok_or("missing substitution target")?;
            assignments.insert(dest, (owner, graph::resolve_ref(m, arg.value).0));
        }
        // Repeated loads with the same resolved source and substitutions
        // share one instance. A second draw in another module stays distinct.
        if let Some(id) = self
            .modules
            .iter()
            .position(|instance| instance.path == path && instance.assignments == assignments)
        {
            self.imports.insert((owner, root), id);
            return Ok(id);
        }
        let id = self.modules.len();
        self.modules.push(Instance {
            path,
            module,
            source,
            assignments,
        });
        self.imports.insert((owner, root), id);
        Ok(id)
    }

    fn binding(&mut self, owner: usize, r: Ref) -> Result<Key, String> {
        let (owner, sym) = match r.ns {
            RefNs::Local => return Err("unbound placeholder".into()),
            RefNs::SelfMod => (owner, r.name),
            RefNs::Module(alias) => {
                let name = self.modules[owner].module.resolve(r.name);
                let child = self.import(owner, alias)?;
                (
                    child,
                    self.modules[child]
                        .module
                        .symbol(name)
                        .ok_or("missing module member")?,
                )
            }
        };
        let instance = &self.modules[owner];
        if let Some(key) = instance.assignments.get(&sym) {
            return Ok(*key);
        }
        let m = instance.module;
        let id = m
            .binding_by_name(sym)
            .ok_or_else(|| format!("unknown binding {}", m.resolve(sym)))?;
        Ok((owner, m.binding(id).rhs))
    }

    fn visit(&mut self, key: Key) -> Result<usize, String> {
        if let Some(index) = self.ids.get(&key) {
            return Ok(*index);
        }
        if self.active.len() > 512 || !self.active.insert(key) {
            return Err("cyclic or deeply nested graph".into());
        }
        let result = self.visit_new(key);
        self.active.remove(&key);
        if let Ok(index) = result {
            self.ids.insert(key, index);
        }
        result
    }

    fn visit_new(&mut self, (owner, id): Key) -> Result<usize, String> {
        let instance = &self.modules[owner];
        let m = instance.module;
        let mut row = Row::default();
        let h = &mut row.header;
        match m.node(id) {
            Node::Lit(v) => {
                let token = m
                    .span_of(id)
                    .and_then(|s| instance.source.get(s.start as usize..s.end as usize));
                row.header = cbor::scalar(v, token)?;
            }
            Node::Ref(_) if m.member_of(id).is_some() => {
                let member = m.member_of(id).unwrap();
                cbor::array(h, 4);
                cbor::text(h, "%member");
                cbor::text(h, member.module().name());
                cbor::text(h, member.module().version());
                cbor::text(h, member.member());
            }
            Node::Ref(r) if r.ns == RefNs::Local => {
                for (depth, scope) in self.locals.iter().rev().enumerate() {
                    if let Some(slot) = scope.iter().position(|&s| s == r.name) {
                        cbor::array(h, 3);
                        cbor::text(h, "%local");
                        cbor::index(h, depth);
                        cbor::index(h, slot);
                        break;
                    }
                }
                if h.is_empty() {
                    return Err("unresolved local".into());
                }
            }
            Node::Ref(r) => {
                let key = self.binding(owner, *r)?;
                let target = self.visit(key)?;
                if !matches!(self.modules[key.0].module.node(key.1), Node::Lit(_)) {
                    return Ok(target);
                }
                // A reference to a constant is a possible differentiation boundary.
                if let Some(&slot) = self.bound.get(&key) {
                    return Ok(slot);
                }
                self.bound.insert(key, self.rows.len());
                cbor::array(h, 2);
                cbor::text(h, "%literal-ref");
                cbor::array(h, 1);
                row.children.push(target);
            }
            Node::Const(sym) => {
                cbor::array(h, 2);
                cbor::text(h, "%const");
                cbor::text(h, m.resolve(*sym));
            }
            Node::Hole => return Err("unresolved placeholder".into()),
            Node::Axis(axis) => {
                let axes = self.axes.last_mut().ok_or("axis outside aggregation")?;
                let next = axes.len();
                let slot = *axes.entry(axis.name).or_insert(next);
                cbor::array(h, 3);
                cbor::text(h, "%axis");
                cbor::index(h, slot);
                cbor::text(
                    h,
                    match axis.variance {
                        None => "",
                        Some(flatppl_core::Variance::Upper) => "+",
                        Some(flatppl_core::Variance::Lower) => "-",
                    },
                );
            }
            Node::Call(call) => {
                let local = call.is_reification() && matches!(call.inputs, Some(Inputs::Spec(_)));
                if let Some(Inputs::Spec(spec)) = &call.inputs
                    && local
                {
                    self.locals.push(spec.iter().map(|(_, r)| r.name).collect());
                }
                let aggregation = matches!(
                    call.head,
                    CallHead::Builtin(BuiltinId::Aggregate | BuiltinId::Metricsum)
                );
                if aggregation {
                    self.axes.push(HashMap::new());
                }
                let result = self.call(owner, call);
                if aggregation {
                    self.axes.pop();
                }
                if local {
                    self.locals.pop();
                }
                row = result?;
            }
        }
        let index = self.rows.len();
        self.rows.push(row);
        Ok(index)
    }

    fn call(&mut self, owner: usize, call: &Call) -> Result<Row, String> {
        let m = self.modules[owner].module;
        let mut row = Row::default();
        let mut labels = Vec::new();
        let mut start = 0;
        let op = match call.head {
            CallHead::Builtin(op) => {
                if op == BuiltinId::Get
                    && call.args.len() == 2
                    && let Node::Lit(flatppl_core::Scalar::Str(name)) = m.node(call.args[1])
                {
                    row.field = Some(name.to_string());
                }
                if op == BuiltinId::LoadData {
                    let input =
                        flatppl_infer::module_source(m, call).ok_or("unresolved data source")?;
                    row.port = Some((self.modules[owner].path.to_string(), input.to_string()));
                    start = 1;
                }
                op.name()
            }
            CallHead::Member(member) => {
                labels.push(format!(
                    "{}@{}",
                    member.module().name(),
                    member.module().version()
                ));
                member.member()
            }
            CallHead::Unresolved(_) => return Err("unresolved operation".into()),
            CallHead::User(head) => {
                let callee = self.visit((owner, head))?;
                if let Some(args) = self.bound_args(owner, head, call, callee)? {
                    row.children.push(callee);
                    row.children.extend(args);
                    return Ok(Row::plain("%call", row.children));
                }
                if !call.named.is_empty()
                    || matches!(&*call.args,[arg] if calling::is_splattable(m,*arg))
                {
                    return Err("unresolved callable argument wiring".into());
                }
                row.children.push(callee);
                "%call"
            }
        };
        for &arg in &call.args[start..] {
            row.children.push(self.visit((owner, arg))?);
        }
        if let Some(inputs) = &call.inputs {
            match inputs {
                Inputs::Auto => labels.push("%auto".to_string()),
                Inputs::Spec(spec) => {
                    labels.push("%explicit".to_string());
                    for (name, r) in spec {
                        // Derivative labels are observable in the result.
                        if !call.is_reification() {
                            labels.push(format!("field:{}", m.resolve(*name)));
                        }
                        if r.ns == RefNs::Local {
                            labels.push("%local".into());
                        } else {
                            labels.push("%boundary".into());
                            let key = self.binding(owner, *r)?;
                            row.children.push(self.visit(key)?);
                        }
                    }
                }
            }
        }
        let mut args = Vec::new();
        for arg in &call.named {
            let label = match arg.kind {
                NamedKind::Field => format!("field:{}", m.resolve(arg.name)),
                NamedKind::Assign => format!("assign:{}", m.resolve(arg.name)),
                NamedKind::Kwarg => format!("key:{}", m.resolve(arg.name)),
            };
            args.push((label, arg.value));
        }
        if call.named.iter().all(|arg| arg.kind != NamedKind::Field) {
            args.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
        for (label, node) in args {
            labels.push(label);
            row.children.push(self.visit((owner, node))?);
        }
        let h = &mut row.header;
        cbor::array(h, if labels.is_empty() { 2 } else { 3 });
        cbor::text(h, op);
        if !labels.is_empty() {
            cbor::array(h, labels.len() + 1);
            cbor::index(h, call.args.len() - start);
            for label in labels {
                cbor::text(h, &label);
            }
        }
        cbor::array(h, row.children.len());
        Ok(row)
    }

    // Resolve in the defining module. Symbols from different modules
    // are comparable only after looking up their spellings.
    fn bound_args(
        &mut self,
        owner: usize,
        head: NodeId,
        call: &Call,
        callee: usize,
    ) -> Result<Option<Vec<usize>>, String> {
        let caller = self.modules[owner].module;
        let (mut child, mut base) = (owner, head);
        let m = loop {
            let m = self.modules[child].module;
            if let Node::Ref(r) = m.node(base)
                && r.ns != RefNs::Local
                && m.member_of(base).is_none()
            {
                (child, base) = self.binding(child, *r)?;
            } else if let Some(get) = graph::expect_call(m, base, BuiltinId::Get)
                && let [value, selector] = *get.args
                && let Node::Lit(Scalar::Str(name)) = m.node(selector)
                && let Some(record) =
                    graph::expect_call(m, graph::resolve_ref(m, value).0, BuiltinId::Record)
                && let Some(field) = record
                    .named
                    .iter()
                    .find(|field| m.resolve(field.name) == &**name)
            {
                base = field.value;
            } else {
                break m;
            }
        };
        let Node::Call(f) = m.node(base) else {
            return Ok(None);
        };
        if !f.is_reification() {
            return Ok(None);
        }
        let inputs = f.inputs.as_ref().unwrap();
        let args = calling::reified_inputs(m, base, inputs).ok_or("missing callable inputs")?;
        let auto = matches!(inputs, Inputs::Auto);
        let mut slots = Vec::new();
        for (i, (name, r)) in args.iter().enumerate() {
            let index = if auto {
                let key = self.binding(child, *r)?;
                let boundary = self.visit(key)?;
                self.position(callee, boundary)
                    .ok_or("ambiguous argument")?
            } else {
                i
            };
            slots.push((index, m.resolve(*name)));
        }
        slots.sort_unstable_by_key(|s| s.0);
        if slots.windows(2).any(|s| s[0].0 == s[1].0) {
            return Err("ambiguous argument".into());
        }

        // A splat reads projections of a single shared value, even when
        // the argument is a literal record or tuple.
        if (auto || slots.len() != 1)
            && call.named.is_empty()
            && let [arg] = *call.args
        {
            let tuple = matches!(caller.type_of(arg), Some(Type::Tuple(_)))
                || graph::expect_call(caller, graph::resolve_ref(caller, arg).0, BuiltinId::Tuple)
                    .is_some();
            if !tuple && !calling::is_splattable(caller, arg) {
                return Err("unresolved argument projection".into());
            }
            let input = self.visit((owner, arg))?;
            let mut values = Vec::new();
            for (i, (_, name)) in slots.into_iter().enumerate() {
                let selector = if tuple {
                    Scalar::Int(i as i64 + 1)
                } else {
                    Scalar::Str(name.into())
                };
                let id = self.rows.len();
                self.rows.push(Row {
                    header: cbor::scalar(&selector, None)?,
                    ..Row::default()
                });
                let mut get = Row::plain(BuiltinId::Get.name(), vec![input, id]);
                if !tuple {
                    get.field = Some(name.into())
                }
                values.push(self.rows.len());
                self.rows.push(get);
            }
            return Ok(Some(values));
        }
        let mut values = Vec::new();
        for (i, (_, name)) in slots.into_iter().enumerate() {
            let node = call
                .args
                .get(i)
                .copied()
                .or_else(|| {
                    call.named
                        .iter()
                        .find(|a| caller.resolve(a.name) == name)
                        .map(|a| a.value)
                })
                .ok_or("unbound argument")?;
            values.push(self.visit((owner, node))?);
        }
        if values.len() != call.args.len() + call.named.len() {
            return Err("invalid argument count".into());
        }
        Ok(Some(values))
    }

    fn position(&self, root: usize, needle: usize) -> Option<usize> {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            if i == needle {
                return Some(seen.len() - 1);
            }
            stack.extend(self.rows[i].children.iter().rev());
        }
        None
    }
}
