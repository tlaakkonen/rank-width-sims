use petgraph::graph::{NodeIndex, UnGraph};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use crate::{decomp::RankDecomposition, utils::{TreeIndex, progbar}};

pub type LeafIndex = u32;

#[derive(Debug, Copy, Clone)]
pub struct CutTreeNode {
    pub parent: Option<TreeIndex>,
    pub left: Option<TreeIndex>,
    pub right: Option<TreeIndex>,
    pub cuts: (LeafIndex, LeafIndex),
    pub width: u32,
    pub weight: u32
}

#[derive(Debug, Copy, Clone)]
pub struct CutTreeLeaf {
    pub parent: Option<TreeIndex>,
    pub vertex: NodeIndex,
    pub weight: u32
}

#[derive(Clone)]
pub struct CutTree {
    pub root: TreeIndex,
    pub nodes: Vec<CutTreeNode>,
    pub leaves: Vec<CutTreeLeaf>
}

impl CutTree {
    pub fn from_rank_decomp<N, E, F: Fn(NodeIndex) -> u32>(mut r: RankDecomposition<'_, N, E, F>, temperature: f32) -> CutTree {
        if r.leaves.len() == 1 {
            return CutTree::singleton(r.leaves[0].v, (r.weight)(r.leaves[0].v))
        }

        let g = r.g;
        let cuts = r.cuts_by_alpha();

        let e = if temperature <= 0.0 || cuts.len() == 1 {
            cuts[0].edge
        } else {
            use rand::distr::Distribution;
            if let Ok(dist) = rand::distr::weighted::WeightedIndex::new(cuts.iter().map(|c| 1.0 / (f32::EPSILON + c.alpha * temperature))) {
                let idx = dist.sample(&mut rand::rng());
                cuts[idx].edge
            } else {
                cuts[0].edge
            }
        };

        // let (e, _, _) = r.balanced_cut();
        if e.i.is_leaf() && e.j.is_leaf() {
            let i = r.leaves[e.i.to_index()].v;
            let j = r.leaves[e.j.to_index()].v;
            CutTree::after_cut(vec![i], vec![(r.weight)(i)], CutTree::singleton(j, (r.weight)(j)))
        } else if e.i.is_leaf() {
            let i = r.leaves[e.i.to_index()].v;
            r.delete_vertex(i);
            if r.is_empty() {
                CutTree::singleton(i, (r.weight)(i))
            } else {
                CutTree::after_cut(vec![i], vec![(r.weight)(i)], CutTree::from_rank_decomp(r, temperature))
            }
        } else if e.j.is_leaf() {
            let j = r.leaves[e.j.to_index()].v;
            r.delete_vertex(j);
            if r.is_empty() {
                CutTree::singleton(j, (r.weight)(j))
            } else {
                CutTree::after_cut(vec![j], vec![(r.weight)(j)], CutTree::from_rank_decomp(r, temperature))
            }
        } else {
            let (_, mut a_cuts, mut b_cuts) = r.edge_width(e, 0);
            let cut_weights = a_cuts.iter().chain(b_cuts.iter()).map(|&c| { (r.weight)(c) }).collect::<Vec<_>>();

            let (mut a, mut b) = r.split_along_edge(e);
            
            if (a_cuts.len() > 0 && a.contains_vertex(a_cuts[0])) || (b_cuts.len() > 0 && b.contains_vertex(b_cuts[0])) {
                for &c in &a_cuts { a.delete_vertex(c); }
                for &c in &b_cuts { b.delete_vertex(c); }
            } else {
                for &c in &a_cuts { b.delete_vertex(c); }
                for &c in &b_cuts { a.delete_vertex(c); }
            }
            a_cuts.append(&mut b_cuts);

            if a.is_empty() && b.is_empty() {
                CutTree::just_cut(a_cuts, cut_weights)
            } else if a.is_empty() {
                CutTree::after_cut(a_cuts, cut_weights, CutTree::from_rank_decomp(b, temperature))
            } else if b.is_empty() {
                CutTree::after_cut(a_cuts, cut_weights, CutTree::from_rank_decomp(a, temperature))
            } else {
                CutTree::merge(CutTree::from_rank_decomp(a, temperature), CutTree::from_rank_decomp(b, temperature), g, a_cuts, cut_weights)
            }
        }
    }

    pub fn singleton(vertex: NodeIndex, weight: u32) -> CutTree {
        CutTree {
            root: TreeIndex::leaf(0),
            nodes: Vec::new(),
            leaves: vec![CutTreeLeaf { parent: None, vertex, weight }]
        }
    }

    pub fn after_cut(v: Vec<NodeIndex>, weight: Vec<u32>, mut t: CutTree) -> CutTree {
        let width = v.len() as u32;
        let wsum = weight.iter().copied().sum::<u32>();
        let parent = TreeIndex::node(t.nodes.len());
        let start = t.leaves.len() as u32;
        for (v, w) in v.into_iter().zip(weight) {
            t.leaves.push(CutTreeLeaf {
                parent: Some(parent), vertex: v, weight: w
            });
        }
        let end = t.leaves.len() as u32;
        t.nodes.push(CutTreeNode {
            parent: None,
            left: Some(t.root),
            right: None,
            cuts: (start, end),
            width,
            weight: t.weight(t.root) + wsum
        });
        *t.parent_mut(t.root) = Some(parent);
        t.root = parent;
        t
    }

    pub fn just_cut(v: Vec<NodeIndex>, weight: Vec<u32>) -> CutTree {
        let wsum = weight.iter().copied().sum::<u32>();
        let parent = TreeIndex::node(0);
        let mut leaves = Vec::new();
        for (v, w) in v.into_iter().zip(weight) {
            leaves.push(CutTreeLeaf {
                parent: Some(parent), vertex: v, weight: w
            });
        }
        let nodes = vec![CutTreeNode {
            parent: None,
            left: None,
            right: None,
            cuts: (0, leaves.len() as u32),
            width: leaves.len() as u32,
            weight: wsum
        }];
        CutTree { root: parent, nodes, leaves }
    }

    pub fn merge<N, E>(mut a: CutTree, mut b: CutTree, g: &UnGraph<N, E>, cut: Vec<NodeIndex>, cut_weights: Vec<u32>) -> CutTree {
        let map_idx = |idx: TreeIndex| {
            if idx.is_leaf() {
                TreeIndex::leaf(idx.to_index() + a.leaves.len())
            } else {
                TreeIndex::node(idx.to_index() + a.nodes.len())
            }
        };
        for node in &mut b.nodes {
            node.parent = node.parent.map(|i| map_idx(i));
            node.left = node.left.map(map_idx);
            node.right = node.right.map(map_idx);
            node.cuts.0 += a.leaves.len() as u32;
            node.cuts.1 += a.leaves.len() as u32;
        }
        for leaf in &mut b.leaves {
            leaf.parent = leaf.parent.map(|i| map_idx(i));
        }
        b.root = map_idx(b.root);
        a.nodes.append(&mut b.nodes);
        a.leaves.append(&mut b.leaves);

        let root = TreeIndex::node(a.nodes.len());

        let start = a.leaves.len() as LeafIndex;
        let wsum = cut_weights.iter().copied().sum::<u32>();
        for (&v, &w) in cut.iter().zip(&cut_weights) {
            a.leaves.push(CutTreeLeaf { parent: Some(root), vertex: v, weight: w })
        } 
        let end = a.leaves.len() as LeafIndex;

        a.nodes.push(CutTreeNode {
            parent: None, left: Some(a.root), right: Some(b.root), weight: a.weight(a.root) + a.weight(b.root) + wsum, width: 0, cuts: (start, end)
        });
        
        a.nodes[root.to_index()].width = a.calculate_width(root, g);
        *a.parent_mut(a.root) = Some(root);
        *a.parent_mut(b.root) = Some(root);
        a.root = root;

        a
    }

    pub fn weight(&self, idx: TreeIndex) -> u32 {
        if idx.is_leaf() {
            self.leaves[idx.to_index()].weight
        } else {
            self.nodes[idx.to_index()].weight
        }
    }

    pub fn parent_mut(&mut self, idx: TreeIndex) -> &mut Option<TreeIndex> {
        if idx.is_leaf() {
            &mut self.leaves[idx.to_index()].parent
        } else {
            &mut self.nodes[idx.to_index()].parent
        }
    }

    pub fn parent(&self, idx: TreeIndex) -> Option<TreeIndex> {
        if idx.is_leaf() {
            self.leaves[idx.to_index()].parent
        } else {
            self.nodes[idx.to_index()].parent
        }
    }

    fn get_leaves_inner(&self, idx: TreeIndex, leaves: &mut Vec<NodeIndex>) {
        if idx.is_leaf() {
            leaves.push(self.leaves[idx.to_index()].vertex)
        } else {
            if let Some(left) = self.nodes[idx.to_index()].left {
                self.get_leaves_inner(left, leaves);
            }
            if let Some(right) = self.nodes[idx.to_index()].right {
                self.get_leaves_inner(right, leaves);
            }
            let cuts = self.nodes[idx.to_index()].cuts;
            leaves.extend((cuts.0..cuts.1).map(|i| self.leaves[i as usize].vertex));
        }
    }

    fn get_leaves(&self, idx: TreeIndex) -> Vec<NodeIndex> {
        let mut leaves = Vec::new();
        self.get_leaves_inner(idx, &mut leaves);
        leaves
    }

    fn calculate_width<N, E>(&self, node: TreeIndex, g: &UnGraph<N, E>) -> u32 {
        assert!(!node.is_leaf());

        let (start, end) = self.nodes[node.to_index()].cuts;
        let cw = end - start;

        let Some(right_idx) = self.nodes[node.to_index()].right else { return cw };
        let Some(left_idx) = self.nodes[node.to_index()].left else { return cw };
        
        let left = self.get_leaves(left_idx);
        let right = self.get_leaves(right_idx);

        // Compute the STANDARD cut-rank width, beause we have already done the cuts!
        let mut mat = bitgauss::BitMatrix::zeros(left.len(), right.len());
        for (row, &i) in left.iter().enumerate() {
            for (col, &j) in right.iter().enumerate() {
                mat.set_bit(row, col, g.contains_edge(i, j));
            }
        }

        cw + 2 * mat.rank() as u32
    }

    pub fn cleanup(&self) -> CutTree {
        fn is_cut_only(t: &CutTree, idx: TreeIndex) -> Option<((u32, u32), Option<TreeIndex>)> {
            if idx.is_leaf() {
                None
            } else {
                let node = t.nodes[idx.to_index()];
                match (node.left, node.right) {
                    (None, None) => Some((node.cuts, None)),
                    (Some(left), None) => Some((node.cuts, Some(left))),
                    (None, Some(right)) => Some((node.cuts, Some(right))),
                    (Some(_), Some(_)) => None
                }
            }
        }

        fn cleanup_inner(leaves: &mut Vec<CutTreeLeaf>, nodes: &mut Vec<CutTreeNode>, t: &CutTree, idx: TreeIndex, parent: Option<TreeIndex>) -> TreeIndex {
            if idx.is_leaf() {
                leaves.push(CutTreeLeaf {
                    parent, 
                    vertex: t.leaves[idx.to_index()].vertex,
                    weight: t.leaves[idx.to_index()].weight
                });
                TreeIndex::leaf(leaves.len() - 1)
            } else {
                if let Some((cuts, mut child)) = is_cut_only(t, idx) {
                    let this = TreeIndex::node(nodes.len());

                    let start = leaves.len() as u32;
                    for i in cuts.0..cuts.1 {
                        leaves.push(CutTreeLeaf {
                            parent: Some(this),
                            vertex: t.leaves[i as usize].vertex,
                            weight: t.leaves[i as usize].weight
                        });
                    }

                    while let Some((ncut, nchild)) = child.and_then(|child| is_cut_only(t, child)) {
                        for i in ncut.0..ncut.1 {
                            leaves.push(CutTreeLeaf {
                                parent: Some(this),
                                vertex: t.leaves[i as usize].vertex,
                                weight: t.leaves[i as usize].weight
                            });
                        }
                        child = nchild;
                    }
                    let end = leaves.len() as u32;


                    nodes.push(CutTreeNode {
                        parent, left: None, right: None, 
                        cuts: (start, end), width: end - start, weight: t.nodes[idx.to_index()].weight
                    });

                    let child = child.map(|child| cleanup_inner(leaves, nodes, t, child, Some(this)));
                    nodes[this.to_index()].left = child;
                    
                    this
                } else {
                    let this = TreeIndex::node(nodes.len());
                    let node = t.nodes[idx.to_index()];

                    let start = leaves.len() as u32;
                    for i in node.cuts.0..node.cuts.1 {
                        leaves.push(CutTreeLeaf {
                            parent: Some(this),
                            vertex: t.leaves[i as usize].vertex,
                            weight: t.leaves[i as usize].weight
                        });
                    }
                    let end = leaves.len() as u32;

                    nodes.push(CutTreeNode {
                        parent, left: None, right: None,
                        cuts: (start, end), width: node.width, weight: node.weight
                    });

                    let left = node.left.map(|left| cleanup_inner(leaves, nodes, t, left, Some(this)));
                    let right = node.right.map(|right| cleanup_inner(leaves, nodes, t, right, Some(this)));
                    nodes[this.to_index()].left = left;
                    nodes[this.to_index()].right = right;

                    this
                }
            }
        }

        let mut leaves = Vec::new();
        let mut nodes = Vec::new();
        let root = cleanup_inner(&mut leaves, &mut nodes, self, self.root, None);
        CutTree { leaves, nodes, root }
    }

    fn log2_terms_inner(&self, root: TreeIndex) -> f32 {
        if self.weight(root) == 0 || root.is_leaf() {
            0.0
        } else {
            let rn = self.nodes[root.to_index()];
            match (rn.left, rn.right) {
                (Some(left), Some(right)) => {
                    let left = self.log2_terms_inner(left);
                    let right = self.log2_terms_inner(right);
                    let m = left.max(right);
                    rn.width as f32 + m + ((left - m).exp2() + (right - m).exp2()).log2()
                },
                (Some(left), None) => {
                    let left = self.log2_terms_inner(left);
                    rn.width as f32 + left
                },
                (None, Some(right)) => {
                    let right = self.log2_terms_inner(right);
                    rn.width as f32 + right
                },
                (None, None) => 0.0
            }
        }
    }

    pub fn log2_terms(&self) -> f32 {
        self.log2_terms_inner(self.root)
    }

    fn width_inner(&self, root: TreeIndex) -> u32 {
        if root.is_leaf() {
            0
        } else {
            let rn = self.nodes[root.to_index()];
            let left = rn.left.map(|left| self.width_inner(left)).unwrap_or(0);
            let right = rn.right.map(|right| self.width_inner(right)).unwrap_or(0);
            left.max(right).max(rn.width)
        }
    }

    pub fn width(&self) -> u32 {
        self.width_inner(self.root)
    }

    pub fn alpha(&self) -> f32 {
        self.log2_terms() / self.weight(self.root) as f32
    }

    fn print_inner(&self, node: TreeIndex, indent: &mut String, last: bool) {
        let char = if last { '╰' } else { '├' };
        if node.is_leaf() {
            println!("{}{}[{:?}: w={:?}, v={:?}]", indent, char, node, self.leaves[node.to_index()].weight, self.leaves[node.to_index()].vertex.index());
        } else {
            let cuts = self.nodes[node.to_index()].cuts;
            let cuts = (cuts.0..cuts.1).map(|i| {
                let l = self.leaves[i as usize];
                format!("[{:?}: w={:?}, v={:?}]", TreeIndex::leaf(i as usize), l.weight, l.vertex.index())
            }).collect::<Vec<_>>().join(", ");

            if self.parent(node).is_some() {
                if cuts.len() > 0 {
                    println!("{}{}[{:?}: w={}, c={}, k={{{}}}]", indent, char, node, self.nodes[node.to_index()].weight, self.nodes[node.to_index()].width, cuts);
                } else {
                    println!("{}{}[{:?}: w={}, c={}]", indent, char, node, self.nodes[node.to_index()].weight, self.nodes[node.to_index()].width);
                }
                if last {
                    indent.push_str("  ");   
                } else {
                    indent.push_str("│ ");
                }
            } else {
                if cuts.len() > 0 {
                    println!("{}[{:?}: w={}, c={}, k={{{}}}]", indent, node, self.nodes[node.to_index()].weight, self.nodes[node.to_index()].width, cuts);
                } else {
                    println!("{}[{:?}: w={}, c={}]", indent, node, self.nodes[node.to_index()].weight, self.nodes[node.to_index()].width);
                }
                indent.push_str(" ");
            }
            if let Some(left) = self.nodes[node.to_index()].left {
                self.print_inner(left, indent, self.nodes[node.to_index()].right.is_none());
            }
            if let Some(right) = self.nodes[node.to_index()].right {
                self.print_inner(right, indent, true);
            }
            if self.parent(node).is_some() {
                indent.pop();
            }
            indent.pop();
        }
    }

    /// Print a unicode rendering of the tree to the terminal.
    pub fn print(&self) {
        if self.root.is_leaf() {
            println!("[{:?}: w={:?}, v={:?}]", self.root, self.leaves[self.root.to_index()].weight, self.leaves[self.root.to_index()].vertex.index());
        } else {
            self.print_inner(self.root, &mut String::new(), true);
        }
        println!("alpha = {}, log2 terms = {}, width = {}", self.alpha(), self.log2_terms(), self.width());
    }

    pub fn dot(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        writeln!(out, "digraph {{").unwrap();
        for (i, node) in self.nodes.iter().enumerate() {
            writeln!(out, "    N{} [label=\"{},{}\", style=filled];", i, node.width, node.weight).unwrap();
        }
        for (i, leaf) in self.leaves.iter().enumerate() {
            writeln!(out, "    L{} [label=\"{},{}\"];", i, leaf.vertex.index(), leaf.weight).unwrap();
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(left) = node.left {
                writeln!(out, "    N{} -> {:?};", i, left).unwrap();
            }
            for j in node.cuts.0..node.cuts.1 {
                writeln!(out, "    N{} -> L{} [style=dotted];", i, j).unwrap();
            }
            if let Some(right) = node.right {
                writeln!(out, "    N{} -> {:?};", i, right).unwrap();
            }
        }
        write!(out, "}}").unwrap();

        out
    }
}

pub fn random_greedy<'g, N: Sync, E: Sync, F: Fn(NodeIndex) -> u32 + Sync>(decomp: &RankDecomposition<'g, N, E, F>, temperature: f32, steps: u32) -> CutTree {
    let bar = progbar(steps as u64);
    let best = std::sync::atomic::AtomicU32::new(f32::INFINITY.to_bits());
    (0..steps).into_par_iter()
        .map(|_| {
            let tree = CutTree::from_rank_decomp(decomp.clone(), temperature);
            let score = tree.log2_terms();
            bar.inc(1);
            if score < f32::from_bits(best.load(std::sync::atomic::Ordering::Relaxed)) {
                bar.set_message(format!("log2 terms = {}", score));
                best.store(score.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            (score, tree)
        }).min_by(|(score1, _), (score2, _)| score1.total_cmp(score2))
        .unwrap().1.cleanup()
}

