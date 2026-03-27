use std::{collections::{BTreeSet, HashMap}, ops::Range, sync::{Arc, RwLock}};
use crate::utils::{TreeIndex, cut_width, progbar};
use petgraph::graph::{NodeIndex, UnGraph};
use rand::seq::SliceRandom;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

#[derive(Debug, Copy, Clone)]
pub struct TreeNode {
    pub a: TreeIndex,
    pub b: TreeIndex, 
    pub c: TreeIndex
}

impl TreeNode {
    fn sub_for(&mut self, i: TreeIndex, j: TreeIndex) {
        if self.a == i {
            self.a = j;
        } else if self.b == i {
            self.b = j;
        } else if self.c == i {
            self.c = j;
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub struct TreeLeaf {
    pub p: TreeIndex, 
    pub v: NodeIndex,
}

pub struct RankDecomposition<'g, N, E, F> {
    pub g: &'g UnGraph<N, E>,
    pub weight: &'g F,
    pub nodes: Vec<TreeNode>,
    pub leaves: Vec<TreeLeaf>,
    node_part: Vec<Range<usize>>,
    node_parents: Vec<TreeIndex>,
    leaf_order: Vec<TreeIndex>,
    weight_prefix: Vec<u32>,
    ranks: Arc<RwLock<HashMap<Vec<NodeIndex>, (u32, Vec<NodeIndex>, Vec<NodeIndex>)>>>
}

impl<'g, N, E, F> Clone for RankDecomposition<'g, N, E, F> {
    fn clone(&self) -> Self {
        Self { 
            g: self.g, weight: self.weight,
            nodes: self.nodes.clone(), leaves: self.leaves.clone(), node_part: self.node_part.clone(),
            node_parents: self.node_parents.clone(), leaf_order: self.leaf_order.clone(), weight_prefix: self.weight_prefix.clone(),
            ranks: self.ranks.clone()
        }
    }
}

impl<'g, N, E, F: Fn(NodeIndex) -> u32> RankDecomposition<'g, N, E, F> {
    /// Find a random decomposition of g with rank-width at most n/3
    pub fn random_decomp(g: &'g UnGraph<N, E>, weight: &'g F) -> RankDecomposition<'g, N, E, F> {
        fn random_tree(indices: Vec<TreeIndex>, nodes: &mut Vec<TreeNode>, leaves: &mut Vec<TreeLeaf>) -> TreeIndex {
            if indices.len() == 1 {
                return indices[0];
            }
            
            let (ra, rb) = if indices.len() > 2 {
                 let mut a = Vec::new();
                let mut b = Vec::new();
                for idx in indices {
                    if (rand::random() || a.len() == 0) && b.len() > 0 {
                        a.push(idx);
                    } else {
                        b.push(idx);
                    }
                }

                let ra = random_tree(a, nodes, leaves);
                let rb = random_tree(b, nodes, leaves);
                (ra, rb)
            } else {
                (indices[0], indices[1])
            };

            nodes.push(TreeNode { a: TreeIndex::node(0), b: ra, c: rb });
            let parent = TreeIndex::node(nodes.len() - 1);
            if ra.is_leaf() {
                leaves[ra.to_index()].p = parent;
            } else {
                nodes[ra.to_index()].a = parent;
            }
            if rb.is_leaf() {
                leaves[rb.to_index()].p = parent;
            } else {
                nodes[rb.to_index()].a = parent;
            }
            parent
        }

        // Divide into random thirds
        let mut indices = (0..g.node_count()).map(|i| i % 3).collect::<Vec<_>>();
        indices.shuffle(&mut rand::rng());
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        let mut leaves = Vec::new();
        for (i, node) in g.node_indices().enumerate() {
            leaves.push(TreeLeaf { p: TreeIndex::node(0), v: node });
            if indices[i] == 0 {
                a.push(TreeIndex::leaf(i));
            } else if indices[i] == 1 {
                b.push(TreeIndex::leaf(i));
            } else {
                c.push(TreeIndex::leaf(i));
            }
        }

        let mut nodes = Vec::new();
        let ra = random_tree(a, &mut nodes, &mut leaves);
        let rb = random_tree(b, &mut nodes, &mut leaves);
        let rc = random_tree(c, &mut nodes, &mut leaves);
        nodes.push(TreeNode { a: ra, b: rb, c: rc });
        let parent = TreeIndex::node(nodes.len() - 1);
        if ra.is_leaf() {
            leaves[ra.to_index()].p = parent;
        } else {
            nodes[ra.to_index()].a = parent;
        }
        if rb.is_leaf() {
            leaves[rb.to_index()].p = parent;
        } else {
            nodes[rb.to_index()].a = parent;
        }
        if rc.is_leaf() {
            leaves[rc.to_index()].p = parent;
        } else {
            nodes[rc.to_index()].a = parent;
        }

        let mut decomp = RankDecomposition {
            node_part: vec![0..0; nodes.len()], node_parents: vec![TreeIndex::node(0); nodes.len()], 
            leaf_order: vec![TreeIndex::leaf(0); leaves.len()],
            weight_prefix: vec![0; leaves.len() + 1],
            leaves, nodes, g, weight, ranks: Arc::new(RwLock::new(HashMap::new()))
        };
        decomp.calculate_partitions();
        decomp
    }

    pub fn path_between(&self, mut i: TreeIndex, j: TreeIndex) -> Vec<TreeIndex> {
        let mut trail = Vec::new();
        if i.is_leaf() {
            trail.push(i);
            i = self.leaves[i.to_index()].p;
        }

        let mut stack = Vec::new();
        let mut prog = 0;
        let mut parent = None;
        loop {
            if i == j {
                trail.push(j);
                return trail;
            } else if (prog == 2 && parent.is_some()) || (prog == 3 && parent.is_none()) || i.is_leaf() {
                (prog, parent) = stack.pop().unwrap();
                i = trail.pop().unwrap();
            } else {
                trail.push(i);
                stack.push((prog + 1, parent));
                let ni = self.nodes[i.to_index()];
                let next = if parent == Some(ni.a) {
                    if prog == 0 { ni.b } else { ni.c }
                } else if parent == Some(ni.b) {
                    if prog == 0 { ni.a } else { ni.c }
                } else if parent == Some(ni.c) {
                    if prog == 0 { ni.a } else { ni.b }
                } else if parent == None {
                    if prog == 0 { ni.a } else if prog == 1 { ni.b } else { ni.c }
                } else { panic!() };
                parent = Some(i);
                i = next;
                prog = 0;
            }
        }
    }

    fn sub_for(&mut self, a: TreeIndex, i: TreeIndex, j: TreeIndex) {
        if a.is_leaf() {
            if self.leaves[a.to_index()].p == i {
                self.leaves[a.to_index()].p = j;
            }
        } else {
            self.nodes[a.to_index()].sub_for(i, j);
        }
    }

    pub fn neighbors(&self, a: TreeIndex) -> impl Iterator<Item=TreeIndex> {
        if a.is_leaf() {
            [Some(self.leaves[a.to_index()].p), None, None].into_iter().flatten()
        } else {
            [Some(self.nodes[a.to_index()].a), Some(self.nodes[a.to_index()].b), Some(self.nodes[a.to_index()].c)].into_iter().flatten()
        }
    }

    fn random_index(&self) -> TreeIndex {
        let i = rand::random_range(0..self.leaves.len() + self.nodes.len());
        if i < self.leaves.len() {
            TreeIndex::leaf(i)
        } else {
            TreeIndex::node(i - self.leaves.len())
        }
    }

    pub fn leaf_swap(&mut self, i: usize, j: usize) {
        let pi = self.leaves[i].p;
        let pj = self.leaves[j].p;
        self.leaves[i].p = pj;
        self.leaves[j].p = pi;
        self.sub_for(pi, TreeIndex::leaf(i), TreeIndex::leaf(j));
        self.sub_for(pj, TreeIndex::leaf(j), TreeIndex::leaf(i));
    }

    pub fn random_leaf_swap(&mut self) {
        if self.leaves.len() < 2 { return }
        let i = rand::random_range(0..self.leaves.len());
        let mut j = rand::random_range(0..self.leaves.len()-1);
        if j >= i { j += 1; }
        self.leaf_swap(i, j);
    }

    pub fn local_swap(&mut self, a: TreeIndex, b: TreeIndex, c: TreeIndex, d: TreeIndex) {
        self.sub_for(a, c, b);
        self.sub_for(d, b, c);
        self.sub_for(c, a, d);
        self.sub_for(b, d, a);
    }

    pub fn random_local_swap(&mut self) {
        if self.nodes.len() < 2 { return }

        let (c, a, b) = loop {
            let ci = rand::random_range(0..self.nodes.len());
            let nc = self.nodes[ci];
            if !nc.a.is_leaf() {
                break (TreeIndex::node(ci), if rand::random() { nc.b } else { nc.c }, nc.a)
            } else if !nc.b.is_leaf() {
                break (TreeIndex::node(ci), if rand::random() { nc.a } else { nc.c }, nc.b)
            } else if !nc.c.is_leaf() {
                break (TreeIndex::node(ci), if rand::random() { nc.a } else { nc.b }, nc.c)
            }
        };

        let nd = self.nodes[b.to_index()];
        let d = if nd.a == c {
            if rand::random() { nd.b } else { nd.c }
        } else if nd.b == c {
            if rand::random() { nd.a } else { nd.c }
        } else {
            if rand::random() { nd.a } else { nd.b }
        };

        self.local_swap(a, b, c, d);
    }

    pub fn move_subtree(&mut self, a: TreeIndex, b: TreeIndex) {
        let path = self.path_between(a, b);
        let ap = path[1];
        let bp = path[path.len() - 2];

        let nap = self.nodes[ap.to_index()];
        if nap.a == a {
            self.sub_for(nap.b, ap, nap.c);
            self.sub_for(nap.c, ap, nap.b);
            self.sub_for(ap, nap.b, b);
            self.sub_for(ap, nap.c, bp);
        } else if nap.b == a {
            self.sub_for(nap.a, ap, nap.c);
            self.sub_for(nap.c, ap, nap.a);
            self.sub_for(ap, nap.a, b);
            self.sub_for(ap, nap.c, bp);
        } else {
            self.sub_for(nap.a, ap, nap.b);
            self.sub_for(nap.b, ap, nap.a);
            self.sub_for(ap, nap.a, b);
            self.sub_for(ap, nap.b, bp);
        }

        self.sub_for(b, bp, ap);
        self.sub_for(bp, b, ap);
    }

    pub fn random_move_subtree(&mut self) {
        if self.nodes.len() + self.leaves.len() < 4 { return }

        let mut count = 0;
        let (a, b) = 'outer: loop {
            count += 1;
            if count > 100 { return }
            let a = self.random_index();
            let b = self.random_index();
            if a == b { continue }
            for n1 in self.neighbors(a) {
                if n1 == b { continue 'outer }
                for n2 in self.neighbors(b) {
                    if n1 == n2 || n2 == a { continue 'outer }
                }
            }
            break (a, b)
        };

        self.move_subtree(a, b);
    }

    pub fn random_move(&mut self) {
        let r = rand::random::<f32>();
        if r < 0.5 {
            self.random_move_subtree();
        } else if r < 0.6 {
            self.random_leaf_swap();
        } else if r < 1.0 {
            self.random_local_swap();
        }
        self.calculate_partitions();
    }

    /// Refresh the partition lists. Necessary for correct results after performing a move. 
    pub fn calculate_partitions(&mut self) {
        if self.leaves.len() == 0 { return; }
        let mut parent = TreeIndex::leaf(0);
        self.leaf_order[0] = parent;
        if self.leaves.len() == 1 { return; }

        let mut pos = self.leaves[0].p;
        let mut prog = 0;
        let mut idx = 1;
        let mut stack = Vec::new();
        loop {
            if pos.is_leaf() {
                self.leaf_order[idx] = pos;
                idx += 1;
            } else if prog == 0 {
                self.node_parents[pos.to_index()] = parent;
                self.node_part[pos.to_index()].start = idx;
            } else if prog == 2 {
                self.node_part[pos.to_index()].end = idx;
            }

            if pos.is_leaf() || prog == 2 {
                let Some((nparent, npos, nprog)) = stack.pop() else { break };
                parent = nparent;
                pos = npos;
                prog = nprog;
            } else {
                stack.push((parent, pos, prog + 1));
                let np = self.nodes[pos.to_index()];
                let next = if parent == np.a {
                    if prog == 0 { np.b } else { np.c }
                } else if parent == np.b {
                    if prog == 0 { np.a } else { np.c }
                } else {
                    if prog == 0 { np.a } else { np.b }
                };
                parent = pos;
                pos = next;
                prog = 0;
            }
        }

        self.weight_prefix[0] = 0;
        for i in 0..self.leaves.len() {
            self.weight_prefix[i + 1] = self.weight_prefix[i] + (self.weight)(self.leaves[i].v);
        }
    }

    /// Find the smaller set of vertices in the cut induced by an edge
    pub fn edge_partition(&self, e: Edge) -> BTreeSet<NodeIndex> {
        let (i, j) = (e.i, e.j);
        let mut set = BTreeSet::new();
        if i.is_leaf() {
            set.insert(self.leaves[i.to_index()].v);
        } else if j.is_leaf() {
            set.insert(self.leaves[j.to_index()].v);
        } else {
            let range = if self.node_parents[i.to_index()] == j {
                self.node_part[i.to_index()].clone()
            } else {
                self.node_part[j.to_index()].clone()
            };
            if 2*(range.end - range.start) <= self.leaves.len() {
                for elem in range {
                    let leaf = self.leaf_order[elem].to_index();
                    set.insert(self.leaves[leaf].v);
                }
            } else {
                for elem in 0..range.start {
                    let leaf = self.leaf_order[elem].to_index();
                    set.insert(self.leaves[leaf].v);
                }
                for elem in range.end..self.leaves.len() {
                    let leaf = self.leaf_order[elem].to_index();
                    set.insert(self.leaves[leaf].v);
                }
            }
        }
        set
    }

    /// Find the weight of one side of the cut induced by an edge. Guaranteed to be the weight of the partition given by edge_partition.
    pub fn edge_weight(&self, e: Edge) -> u32 {
        if e.i.is_leaf() {
            (self.weight)(self.leaves[e.i.to_index()].v)
        } else if e.j.is_leaf() {
            (self.weight)(self.leaves[e.j.to_index()].v)
        } else {
            let range = if self.node_parents[e.i.to_index()] == e.j {
                self.node_part[e.i.to_index()].clone()
            } else {
                self.node_part[e.j.to_index()].clone()
            };
            let w = self.weight_prefix[range.end] - self.weight_prefix[range.start];
            if 2*(range.end - range.start) <= self.leaves.len() {
                w
            } else {
                self.weight_prefix[self.leaves.len()] - w
            }
        }
    }

    pub fn vertex_indices(&self) -> impl Iterator<Item=NodeIndex> {
        self.leaves.iter().map(|l| l.v)
    }

    /// Find the modified cut-rank of the cut induced by an edge, or thresh if is less than thresh.
    /// Returns a tuple of the width and the lists of vertices that are cut on each side.
    pub fn edge_width(&mut self, e: Edge, thresh: u32) -> (u32, Vec<NodeIndex>, Vec<NodeIndex>) {
        let part = self.edge_partition(e);

        // Single-node partitions have width zero iff the node has degree zero and width 1 otherwise
        if part.len() == 1 {
            let idx = *part.first().unwrap();
            return if self.g.neighbors_undirected(idx).next().is_none() {
                (0, Vec::new(), Vec::new())
            } else {
                (1, vec![idx], Vec::new())
            }
        } else if part.len() == 0 {
            return (0, Vec::new(), Vec::new())
        }

        // If the partition is smaller than the threshold, we do not
        // need to bother calculating the actual width
        if part.len() <= thresh as usize {
            return (thresh, Vec::new(), Vec::new())
        }

        let complement = BTreeSet::from_iter(self.vertex_indices().filter(|idx| !part.contains(idx))).into_iter().collect::<Vec<_>>();
        let part = part.into_iter().collect::<Vec<_>>();

        // If this partition is cached, use the cache
        if let Some(res) = self.ranks.read().unwrap().get(&part) {
            return res.clone()
        }

        // Compute the actual modified cut-rank width
        let mut mat = bitgauss::BitMatrix::zeros(part.len(), complement.len());
        for (row, &i) in part.iter().enumerate() {
            for (col, &j) in complement.iter().enumerate() {
                mat.set_bit(row, col, self.g.contains_edge(i, j));
            }
        }

        
        let (width, a_cut, b_cut) = cut_width(mat);
        let a_cut = a_cut.into_iter().map(|i| part[i as usize]).collect::<Vec<_>>();
        let b_cut = b_cut.into_iter().map(|i| complement[i as usize]).collect::<Vec<_>>();


        let res = (width, a_cut, b_cut);
        self.ranks.write().unwrap().insert(part, res.clone());
        res
    }

    /// Iterate over the edges of the decomposition
    pub fn iter_edges(&self) -> EdgeIterator {
        EdgeIterator { idx: 0 }
    }

    /// Find the squared-sum score and width of the decomposition
    pub fn score(&mut self, thresh: u32) -> (f32, f32) {
        let mut total = 0.0f32;
        let mut max = 0.0f32;
        let mut edges = self.iter_edges();
        while let Some(e) = edges.next(&*self) {
            let width = self.edge_width(e, thresh).0 as f32;
            total += width * width;
            max = max.max(width);
        }

        (total + self.leaves.len() as f32 * max * max, max)
    }

    /// Find the most balanced cut induced by an edge, with the given vertex weights.
    /// Returns the edge and the weight of each side of the cut (in sorted order)
    pub fn balanced_cut(&self) -> (Edge, u32, u32) {
        let total = self.weight_prefix[self.leaves.len()];
        let mut edges = self.iter_edges();
        let mut best_edge = None;
        let mut best_score = u32::MAX;
        while let Some(e) = edges.next(self) {
            let w = self.edge_weight(e);
            let score = w.abs_diff(total - w);
            if best_edge.is_none() || score < best_score {
                best_edge = Some(e);
                best_score = score;
            }
        }
        let edge = best_edge.unwrap();
        let w1 = self.edge_weight(edge);
        let w2 = total - w1;
        (edge, w1.min(w2), w1.max(w2))
    }

    /// Find the edge-induced cut with the lowest 'effective alpha'.
    /// Returns the edge, its width, the weight of each side (in sorted order), and the alpha.
    pub fn cuts_by_alpha(&mut self) -> Vec<Cut> {
        fn approx_alpha(n: u32, a: u32, b: u32, w: u32) -> f32 {
            let mut alpha = (w as f32 + 1.0) / (n - a.max(b)) as f32;
            for _ in 0..10 {
                alpha = w as f32 / (n - a.max(b)) as f32 + (1.0 + (-alpha * a.abs_diff(b) as f32).exp2()).log2() / (n - a.max(b)) as f32;
            }
            alpha
        }

        let total = self.weight_prefix[self.leaves.len()];
        let mut edges = self.iter_edges();
        let mut cuts = Vec::new();
        while let Some(e) = edges.next(self) {
            let w = self.edge_weight(e);
            let (width, a_cut, b_cut) = self.edge_width(e, 0);
            let a_cut_weight = a_cut.into_iter().map(|n| (self.weight)(n)).sum::<u32>();
            let b_cut_weight = b_cut.into_iter().map(|n| (self.weight)(n)).sum::<u32>();
            let alpha = approx_alpha(total, w - a_cut_weight, total - w - b_cut_weight, width);
            cuts.push(Cut { edge: e, w1: w - a_cut_weight, w2: w - b_cut_weight, width, alpha });
        }

        cuts.sort_by(|a, b| a.alpha.total_cmp(&b.alpha));
        cuts
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.len() == 0
    }

    fn print_inner(&self, parent: Option<TreeIndex>, node: TreeIndex, indent: &mut String, last: bool) {
        let char = if last { '╰' } else { '├' };
        if node.is_leaf() {
            assert!(Some(self.leaves[node.to_index()].p) == parent);
            println!("{}{}[{:?}: {:?}]", indent, char, node, self.leaves[node.to_index()].v);
        } else {
            if parent.is_some() {
                println!("{}{}[{:?}]", indent, char, node);
                if last {
                    indent.push_str("  ");   
                } else {
                    indent.push_str("│ ");
                }
            } else {
                println!("{}[{:?}]", indent, node);
                indent.push_str(" ");
            }
            let nn = self.nodes[node.to_index()];
            if Some(nn.a) == parent {
                self.print_inner(Some(node), self.nodes[node.to_index()].b, indent, false);
                self.print_inner(Some(node), self.nodes[node.to_index()].c, indent, true);
            } else if Some(nn.b) == parent {
                self.print_inner(Some(node), self.nodes[node.to_index()].a, indent, false);
                self.print_inner(Some(node), self.nodes[node.to_index()].c, indent, true);
            } else if Some(nn.c) == parent {
                self.print_inner(Some(node), self.nodes[node.to_index()].a, indent, false);
                self.print_inner(Some(node), self.nodes[node.to_index()].b, indent, true);
            } else if parent.is_none() {
                self.print_inner(Some(node), self.nodes[node.to_index()].a, indent, false);
                self.print_inner(Some(node), self.nodes[node.to_index()].b, indent, false);
                self.print_inner(Some(node), self.nodes[node.to_index()].c, indent, true);
            } else { panic!("{:?} {:?}", parent, nn) }
            if parent.is_some() {
                indent.pop();
            }
            indent.pop();
        }
    }

    /// Print a unicode rendering of the tree to the terminal.
    pub fn print(&self) {
        if self.leaves.len() == 1 {
            println!("[{:?}: {:?}]", TreeIndex::leaf(0), self.leaves[0].v);
        } else if self.leaves.len() == 2 {
            assert!(self.leaves[0].p == TreeIndex::leaf(1) && self.leaves[1].p == TreeIndex::leaf(0));
            println!("[{:?}: {:?}]\n╰[{:?}: {:?}]", 
                TreeIndex::leaf(0), self.leaves[0].v,
                TreeIndex::leaf(1), self.leaves[1].v
            );
        } else {
            self.print_inner(None, TreeIndex::node(self.nodes.len() - 1), &mut String::new(), true);
        }
    }

    /// Delete a vertex from the decomposition.
    pub fn delete_vertex(&mut self, v: NodeIndex) {
        let mut found = false;
        for idx in 0..self.leaves.len() {
            if self.leaves[idx].v == v {
                self.delete_leaf(idx);
                self.calculate_partitions();
                found = true;
                break;
            }
        }

        if !found { panic!("could not find vertex"); }

        // Invalidate the cache
        self.ranks = Arc::new(RwLock::new(HashMap::new()));
    }

    pub fn contains_vertex(&self, v: NodeIndex) -> bool {
        for idx in 0..self.leaves.len() {
            if self.leaves[idx].v == v {
                return true
            }
        }
        false
    }

    fn delete_leaf(&mut self, idx: usize) {
        // Connect the neighbors of the parent that are not v to each other
        let p = self.leaves[idx].p;

        if p.is_leaf() {
            self.leaves.remove(idx);
            if p.to_index() != idx {
                if p.to_index() > idx {
                    self.leaves[p.to_index() - 1].p = TreeIndex::leaf(p.to_index() - 1);
                } else {
                    self.leaves[p.to_index()].p = p;
                }
            }
            return
        }

        let pidx =  p.to_index();
        let np = self.nodes[pidx];
        if np.a == TreeIndex::leaf(idx) {
            self.sub_for(np.b, p, np.c);
            self.sub_for(np.c, p, np.b);
        } else if np.b == TreeIndex::leaf(idx) {
            self.sub_for(np.a, p, np.c);
            self.sub_for(np.c, p, np.a);
        } else if np.c == TreeIndex::leaf(idx) {
            self.sub_for(np.a, p, np.b);
            self.sub_for(np.b, p, np.a);
        } else { panic!() }

        // Update the node and leaf indices
        self.nodes.remove(pidx);
        self.leaves.remove(idx);
        for n in &mut self.nodes {
            if n.a.is_leaf() && n.a.to_index() > idx { n.a = TreeIndex::leaf(n.a.to_index() - 1); }
            if n.b.is_leaf() && n.b.to_index() > idx { n.b = TreeIndex::leaf(n.b.to_index() - 1); }
            if n.c.is_leaf() && n.c.to_index() > idx { n.c = TreeIndex::leaf(n.c.to_index() - 1); }
            if !n.a.is_leaf() && n.a.to_index() > pidx { n.a = TreeIndex::node(n.a.to_index() - 1); }
            if !n.b.is_leaf() && n.b.to_index() > pidx { n.b = TreeIndex::node(n.b.to_index() - 1); }
            if !n.c.is_leaf() && n.c.to_index() > pidx { n.c = TreeIndex::node(n.c.to_index() - 1); }
        }
        for l in &mut self.leaves {
            if !l.p.is_leaf() {
                if l.p.to_index() > pidx { l.p = TreeIndex::node(l.p.to_index() - 1); }
            } else {
                if l.p.to_index() > idx { l.p = TreeIndex::leaf(l.p.to_index() - 1); }
            }
        }
    }

    /// Split this decomposition along an edge-cut. This is equivalent to cloning and then deleting 
    /// the leaves on the wrong side of the cut. Returns a pair of rank decompositions so that the 
    /// first contains the descendants of e.i and the second contains the descendants of e.j. 
    /// The cut may not exclude a single vertex - if this is the case, use delete_vertex instead.
    pub fn split_along_edge(&self, e: Edge) -> (RankDecomposition<'g, N, E, F>, RankDecomposition<'g, N, E, F>) {
        assert!(!e.i.is_leaf() && !e.j.is_leaf());

        fn gather<N, E, F>(tree: &RankDecomposition<N, E, F>, parent: TreeIndex, node: TreeIndex, found: &mut Vec<TreeIndex>) {
            found.push(node);
            if node.is_leaf() { return }
            let n = tree.nodes[node.to_index()];
            if n.a != parent { gather(tree, node, n.a, found); }
            if n.b != parent { gather(tree, node, n.b, found); }
            if n.c != parent { gather(tree, node, n.c, found); }
        }

        let mut i_side = Vec::new();
        gather(self, e.j, e.i, &mut i_side);
        let mut j_side = Vec::new();
        gather(self, e.i, e.j, &mut j_side);

        fn subtree<'g, N, E, F: Fn(NodeIndex) -> u32>(tree: &RankDecomposition<'g, N, E, F>, set: Vec<TreeIndex>, root: TreeIndex, parent: TreeIndex) -> RankDecomposition<'g, N, E, F> {
            let mut leaves = Vec::new();
            let mut nodes = Vec::new();
            let mut map = HashMap::new();
            for &elem in &set { 
                if elem == root { continue }
                if elem.is_leaf() {
                    leaves.push(tree.leaves[elem.to_index()]);
                    map.insert(elem, TreeIndex::leaf(leaves.len() - 1));
                } else {
                    nodes.push(tree.nodes[elem.to_index()]);
                    map.insert(elem, TreeIndex::node(nodes.len() - 1));
                }

            }

            let mut sub_for = |a: TreeIndex, i: TreeIndex, j: TreeIndex| {
                if a.is_leaf() {
                    if leaves[map[&a].to_index()].p == i {
                        leaves[map[&a].to_index()].p = j;
                    }
                } else {
                    nodes[map[&a].to_index()].sub_for(i, j);
                }
            };
            let rn = tree.nodes[root.to_index()];
            if parent == rn.a {
                sub_for(rn.b, root, rn.c);
                sub_for(rn.c, root, rn.b);
            } else if parent == rn.b {
                sub_for(rn.a, root, rn.c);
                sub_for(rn.c, root, rn.a);
            } else if parent == rn.c {
                sub_for(rn.a, root, rn.b);
                sub_for(rn.b, root, rn.a);
            }

            for leaf in &mut leaves {
                leaf.p = map[&leaf.p];
            }
            for node in &mut nodes {
                node.a = map[&node.a];
                node.b = map[&node.b];
                node.c = map[&node.c];
            }

            let mut decomp = RankDecomposition {
                node_part: vec![0..0; nodes.len()], node_parents: vec![TreeIndex::node(0); nodes.len()],
                leaf_order: vec![TreeIndex::leaf(0); leaves.len()],
                weight_prefix: vec![0; leaves.len() + 1],
                ranks: Arc::new(RwLock::new(HashMap::new())),
                g: tree.g, weight: tree.weight, nodes, leaves
            };
            decomp.calculate_partitions();
            decomp
        }
        
        (subtree(self, i_side, e.i, e.j), subtree(self, j_side, e.j, e.i))
    }
}

#[derive(Debug, Copy, Clone)]
pub struct Cut {
    pub edge: Edge,
    pub w1: u32,
    pub w2: u32,
    pub width: u32,
    pub alpha: f32
}

pub struct EdgeIterator {
    idx: usize
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Edge {
    pub i: TreeIndex,
    pub j: TreeIndex
}

impl EdgeIterator {
    pub fn next<N, E, F>(&mut self, decomp: &RankDecomposition<N, E, F>) -> Option<Edge> {
        if self.idx < decomp.leaves.len() {
            let i = TreeIndex::leaf(self.idx);
            let j = decomp.leaves[self.idx].p;
            self.idx += 1;
            Some(if i < j { Edge { i, j } } else { Edge { i: j, j: i } })
        } else if self.idx < decomp.leaves.len() + decomp.nodes.len() {
            let node = self.idx - decomp.leaves.len();
            let i = TreeIndex::node(node);
            let j = decomp.node_parents[node];
            self.idx += 1;
            Some(if i < j { Edge { i, j } } else { Edge { i: j, j: i } })
        } else {
            None
        }
    }
}

fn anneal_worker<'g, N, E, F: Fn(NodeIndex) -> u32>(d: RankDecomposition<'g, N, E, F>, steps: usize, q: usize, mb: &indicatif::MultiProgress) -> RankDecomposition<'g, N, E, F> {
    let mut decomp = d.clone();
    let mut best_decomp = decomp.clone();
    let (mut best_score, _) = decomp.score(0);
    let (mut score, mut width) = decomp.score(0);

    let mut temp = 1.0;
    let rate = (0.05 / 1.0f64).powf(1.0 / (steps as f64));

    let bar = mb.add(progbar(steps as u64));
    for _ in 0..steps {
        for _ in 0..q {
            let mut new_decomp = decomp.clone();
            new_decomp.random_move();
            let (new_score, new_width) = new_decomp.score(0);
            
            let keep = if new_score < score {
                true
            } else {
                rand::random_bool((-((new_score - score) as f64) / temp).exp())
            };
            if keep {
                score = new_score;
                width = new_width;
                decomp = new_decomp;
            }

            if score < best_score {
                best_score = score;
                best_decomp = decomp.clone();
                bar.set_message(format!("width = {}, score = {}", width, best_score));
            } 
        }
        temp *= rate;
        bar.inc(1);
    }
    bar.finish_and_clear();
    best_decomp
}

pub fn anneal_decomp<'g, N: Sync, E: Sync, F: Fn(NodeIndex) -> u32 + Sync>(g: &'g UnGraph<N, E>, steps: usize, q: usize, weight: &'g F, repeats: usize) -> RankDecomposition<'g, N, E, F> {
    let mb = indicatif::MultiProgress::new();
    (0..repeats).into_par_iter().map(|_| {
        let mut decomp = anneal_worker(RankDecomposition::random_decomp(g, weight), steps, q, &mb);
        (decomp.score(0).0, decomp)
    }).min_by(|(score1, _), (score2, _)| score1.total_cmp(score2)).unwrap().1
}
