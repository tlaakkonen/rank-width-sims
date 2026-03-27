use std::collections::{HashMap};

use quizx::{graph::{BasisElem, EType, GraphLike, VType}};

mod decomp;
mod cuts;
mod utils;

fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build_global()
        .unwrap();

    let mut args = std::env::args();
    args.next();
    let gtype = args.next().unwrap();
    
    let g = if gtype == "erdosrenyi" {
        let n = args.next().unwrap().parse::<u32>().unwrap();
        let p = args.next().unwrap().parse::<f32>().unwrap();
        let mut g = quizx::hash_graph::Graph::new();
        let vertices = (0..n).map(|_| g.add_vertex_with_phase(VType::Z, (1, 4))).collect::<Vec<_>>();
        for i in 0..vertices.len() {
            for j in i+1..vertices.len() {
                if rand::random_bool(p as f64) {
                    g.add_edge_with_type(i, j, EType::H);
                }
            }
        }
        g
    } else if gtype == "cliffordt" {
        let qubits = args.next().unwrap().parse::<u32>().unwrap();
        let gates = args.next().unwrap().parse::<u32>().unwrap();
        let tpercent = args.next().unwrap().parse::<f32>().unwrap();
        let circ = quizx::generate::RandomCircuitBuilder::default()
            .clifford_t(tpercent)
            .depth(gates as usize)
            .qubits(qubits as usize)
            .build();
        let mut g: quizx::hash_graph::Graph = circ.to_graph();
        g.plug_inputs(&vec![BasisElem::Z0; qubits as usize]);
        g.plug_outputs(&vec![BasisElem::Z0; qubits as usize]);
        g.x_to_z();
        quizx::simplify::full_simp(&mut g);
        g
    } else if gtype == "pauli" {
        let qubits = args.next().unwrap().parse::<u32>().unwrap();
        let gadgets = args.next().unwrap().parse::<u32>().unwrap();
        let minweight = args.next().unwrap().parse::<u32>().unwrap();
        let maxweight = args.next().unwrap().parse::<u32>().unwrap();
        let circ = quizx::generate::RandomPauliGadgetCircuitBuilder::default()
            .depth(gadgets as usize)
            .qubits(qubits as usize)
            .min_weight(minweight as usize)
            .max_weight(maxweight as usize)
            .build();
        let mut g: quizx::hash_graph::Graph = circ.to_graph();
        g.plug_inputs(&vec![BasisElem::Z0; qubits as usize]);
        g.plug_outputs(&vec![BasisElem::Z0; qubits as usize]);
        g.x_to_z();
        quizx::simplify::full_simp(&mut g);
        g
    } else {
        panic!("graph type {} is not supported", gtype);
    };
    
    if g.num_vertices() == 0 {
        println!("0 0 0 0 0 0");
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
    let mut decomp = decomp::anneal_decomp(&pg, 1000, 100, &weight, 8);
    let score = decomp.score(0);
    let tree = cuts::random_greedy(&decomp, 0.05, 5000);
    println!("{:?} {:?} {:?} {:?} {:?} {:?}", tree.alpha(), tree.log2_terms(), tree.width(), tree.weight(tree.root), score.0, score.1);
}

