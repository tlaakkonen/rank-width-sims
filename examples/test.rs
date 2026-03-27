use std::collections::HashMap;
use quizx::{graph::{EType, GraphLike, VType}};

fn main() {
    // println!("{:?}", rank_sims::utils::bipartite_maximum_independent_set(5, 5, &[
    //     (0, 0), (1, 1), (2, 2), (3, 3), (4, 4)
    // ]));
    
    // rayon::ThreadPoolBuilder::new()
    //     .num_threads(8)
    //     .build_global()
    //     .unwrap();

    let n = 8;
    let p = 0.5;
    let mut g = quizx::hash_graph::Graph::new();
    let vertices = (0..n).map(|_| g.add_vertex_with_phase(VType::Z, (1, 4))).collect::<Vec<_>>();
    for i in 0..vertices.len() {
        for j in i+1..vertices.len() {
            if rand::random_bool(p as f64) {
                g.add_edge_with_type(i, j, EType::H);
            }
        }
    }
    
    if g.num_vertices() == 0 {
        println!("0 0 0 0");
        return
    }

    let mut pg = petgraph::Graph::new_undirected();
    let mut map = HashMap::new();
    for v in g.vertices() {
        assert_eq!(g.vertex_type(v), VType::Z);
        map.insert(v, pg.add_node(!g.phase(v).is_clifford()));
    }
    for (i, j, ty) in g.edges() {
        assert_eq!(ty, EType::H);
        pg.add_edge(map[&i], map[&j], ());
    }

    let weight = |n| pg[n] as u32;
    let decomp = rank_sims::decomp::anneal_decomp(&pg, 1000, 100, &weight, 1);
    decomp.print();
    let tree = rank_sims::cuts::random_greedy(&decomp, 0.05, 5000);
    tree.print();
    // rank_sims::utils::MIS_ENABLE.store(false, std::sync::atomic::Ordering::Relaxed);
    // let tree = rank_sims::cuts::random_greedy(&decomp, 0.05, 5000);
    // tree.print();
    println!("{}", tree.dot());

    println!("{:?}", petgraph::dot::Dot::new(&pg));

    // println!("{}, {}", rank_sims::utils::MIS_WON.load(std::sync::atomic::Ordering::Relaxed), rank_sims::utils::MIS_LOST.load(std::sync::atomic::Ordering::Relaxed));
}

