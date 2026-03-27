use std::{collections::HashSet, num::NonZeroU32};

use bitgauss::BitMatrix;
use petgraph::{graph::DiGraph, visit::{DfsEvent, EdgeFiltered, EdgeRef}};

#[derive(Copy, Clone, PartialEq, PartialOrd, Eq, Hash)]
pub struct TreeIndex {
    idx: NonZeroU32
}

impl TreeIndex {
    pub fn node(idx: usize) -> TreeIndex {
        TreeIndex { idx: NonZeroU32::new((idx + 1) as u32).unwrap() }
    } 

    pub fn leaf(idx: usize) -> TreeIndex {
        TreeIndex { idx: NonZeroU32::new((idx + 1) as u32 | 0x80000000).unwrap() }
    } 

    pub fn to_index(&self) -> usize {
        (u32::from(self.idx) & 0x7fffffff) as usize - 1
    }

    pub fn is_leaf(&self) -> bool {
        u32::from(self.idx) & 0x80000000 != 0
    }
}

impl std::fmt::Debug for TreeIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_leaf() {
            write!(f, "L{}", self.to_index())
        } else {
            write!(f, "N{}", self.to_index())
        }
    }
}

pub fn bipartite_maximum_independent_set(na: u32, nb: u32, edges: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    // Make G_inf
    let mut g = DiGraph::new();
    (0..na+nb).for_each(|_| { g.add_node(0); });
    g.extend_with_edges(edges.iter().map(|&(i, j)| {
        (i, j + na, u32::MAX)
    }));
    let u = g.add_node(u32::MAX);
    let v = g.add_node(u32::MAX);
    for n in g.node_indices() {
        if n == u || n == v { continue }
        if (n.index() as u32) < na {
            g.add_edge(u, n, 1);
        } else {
            g.add_edge(n, v, 1);
        }
    }

    // Max-flow
    let (_, flow) = petgraph::algo::dinics(&g, u, v);
    for edge in g.edge_indices() {
        g[edge] -= flow[edge.index()];
        if flow[edge.index()] != 0 {
            let (s, t) = g.edge_endpoints(edge).unwrap();
            g.add_edge(t, s, flow[edge.index()]);
        }
    }

    // Min-cut
    let residual = EdgeFiltered::from_fn(&g, |edge| {
        *edge.weight() > 0
    });
    let mut a_s = Vec::new();
    let mut b_s = Vec::new();
    petgraph::visit::depth_first_search(&residual, [u], |ev| {
        if let DfsEvent::Discover(v, _) = ev {
            let v = v.index() as u32;
            if v < na {
                a_s.push(v);
            } else {
                b_s.push(v - na);
            }
        }
    });

    // Max independent set
    a_s.sort();
    let b_t = (0..nb).filter(|b| !b_s.contains(b)).collect::<Vec<_>>();

    (a_s, b_t)
}

fn cut_width_mis(mat: BitMatrix) -> (u32, Vec<u32>, Vec<u32>) {
    use bitgauss::RowOps;

    if mat.is_zero() {
        return (0, Vec::new(), Vec::new())
    }

    // Identify cut-able columns
    let mut rmat = mat.clone();
    let mut cols = Vec::new();
    rmat.gauss(true);
    let trmat = rmat.transposed();
    let mut rank = mat.rows();
    for row in 0..mat.rows() {
        if rmat.row_weight(row) == 0 { rank -= 1; }
        if rmat.row_weight(row) != 1 { continue }
        let pcol = rmat.row(row).first_one_in_range(0, mat.cols()).unwrap();
        if trmat.row_weight(pcol) != 1 { continue }
        cols.push(pcol as u32);
    }

    if rank == mat.cols() {
        return (mat.cols() as u32, Vec::new(), (0..mat.cols() as u32).collect())
    } else if rank == mat.rows() {
        return (mat.rows() as u32, (0..mat.rows() as u32).collect(), Vec::new())
    }

    // Identify cut-able rows
    let mut tmat = mat.transposed();
    let mut rows = Vec::new();
    tmat.gauss(true);
    let ttmat = tmat.transposed();
    for col in 0..mat.cols() {
        if tmat.row_weight(col) != 1 { continue }
        let prow = tmat.row(col).first_one_in_range(0, mat.rows()).unwrap();
        if ttmat.row_weight(prow) != 1 { continue }
        rows.push(prow as u32);
    }

    // Find the edges of the incidence graph
    let mut edges = Vec::new();
    let r = mat.rank();
    for (i, &row) in rows.iter().enumerate() {
        let mut rmat = mat.clone();
        rmat.add_row(row as usize, row as usize);
        if rmat.is_zero() {
            edges.extend((0..cols.len()).map(|j| (i as u32, j as u32)));
            continue
        }

        for (j, &col) in cols.iter().enumerate() {
            let mut rcmat = rmat.transposed();
            rcmat.add_row(col as usize, col as usize);
            if rcmat.rank() != r - 2 {
                edges.push((i as u32, j as u32));
            }
        }
    }

    // Find the MIS of the graph
    let (mut a_cuts, mut b_cuts) = bipartite_maximum_independent_set(rows.len() as u32, cols.len() as u32, &edges);
    a_cuts.iter_mut().for_each(|a| { *a = rows[*a as usize]; });
    b_cuts.iter_mut().for_each(|b| { *b = cols[*b as usize]; });

    // Check it
    let mut cmat = mat.clone();
    let mut r = cmat.rank();
    for &row in &a_cuts {
        cmat.add_row(row as usize, row as usize);
        let nr = cmat.rank();
        assert_eq!(nr, r - 1);
        r -= 1;
    }
    cmat.transpose_inplace();
    for &col in &b_cuts {
        cmat.add_row(col as usize, col as usize);
        let nr = cmat.rank();
        assert_eq!(nr, r - 1);
        r -= 1;
    }

    ((2 * r + a_cuts.len() + b_cuts.len()) as u32, a_cuts, b_cuts)
}

// fn cut_width_greedy_rc(mut mat: BitMatrix) -> (u32, Vec<u32>, Vec<u32>) {
//     use bitgauss::RowOps;

//     let mut a_cut = Vec::new();
//     let mut b_cut = Vec::new();

//     let mut rmat = mat.transposed();
//     rmat.gauss(true);
//     let rrmat = rmat.transposed();

//     for i in 0..mat.rows() {
//         if rrmat.row_weight(i) != 1 { continue }
//         let pcol = rrmat.row(i).first_one_in_range(0, mat.cols()).unwrap();
//         if rmat.row_weight(pcol) != 1 { continue }
//         a_cut.push(i as u32);
//         mat.add_row(i, i);
//     }

//     mat.gauss(true);
//     let mut tmat = mat.transposed();
//     for i in 0..mat.cols() {
//         if tmat.row_weight(i) != 1 { continue }
//         let prow = tmat.row(i).first_one_in_range(0, mat.rows()).unwrap();
//         if mat.row_weight(prow) != 1 { continue }
//         b_cut.push(i as u32);
//         tmat.add_row(i, i);
//     }
//     let rank = tmat.rank();

//     (2*rank as u32 + a_cut.len() as u32 + b_cut.len() as u32, a_cut, b_cut)
// }

// fn cut_width_greedy(mat: BitMatrix) -> (u32, Vec<u32>, Vec<u32>) {
//     let rcres = cut_width_greedy_rc(mat.clone());
//     if rcres.1.len() == mat.rows() || rcres.2.len() == mat.cols() { return rcres }
//     let crres = cut_width_greedy_rc(mat.transposed());
//     if rcres.0 <= crres.0 {
//         rcres
//     } else {
//         (crres.0, crres.2, crres.1)
//     }
// }

pub fn cut_width(mat: BitMatrix) -> (u32, Vec<u32>, Vec<u32>) {
    // let greedy = cut_width_greedy(mat.clone());
    // if !MIS_ENABLE.load( std::sync::atomic::Ordering::Relaxed) {
    //     return greedy
    // }
    let mis = cut_width_mis(mat);
    // assert!(mis.0 <= greedy.0);
    // if mis.0 < greedy.0 {
    //     println!("MIS wins: {} => {}", greedy.0, mis.0);
    //     MIS_WON.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // } else {
    //     MIS_LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // }
    mis
}

pub fn progbar(total: u64) -> indicatif::ProgressBar {
    let bar = indicatif::ProgressBar::new(total);
    bar.set_style(indicatif::ProgressStyle::with_template("[{elapsed}, eta {eta}] {bar:40.cyan/blue} {pos:>7}/{len:7} {msg}")
        .unwrap()
        .progress_chars("=>-"));
    bar
}
