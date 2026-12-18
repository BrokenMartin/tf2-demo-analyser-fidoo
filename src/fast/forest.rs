//! LightGBM models of the learned algorithms, laid out for fast evaluation.
//!
//! Gives exactly the result of the plain `Tree::predict` loops in src/algorithms: the trees are
//! walked several at a time, but their values are added in the original order.

use serde::Deserialize;

/// One tree as the training scripts export it. Child index >= 0 is a node, < 0 is leaf `!index`.
#[derive(Deserialize, Clone)]
pub struct TreeJson {
    feature: Vec<u16>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    default_left: Vec<bool>,
    /// 0 none (NaN -> 0), 1 zero, 2 NaN
    missing: Vec<u8>,
    leaf: Vec<f64>,
}

#[derive(Deserialize, Clone)]
pub struct BoosterJson {
    #[serde(default)]
    pub features: Vec<String>,
    pub trees: Vec<TreeJson>,
}

/// How the original algorithm compares a (f32) feature with a threshold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Compare {
    /// `f64::from(x) <= threshold` with `threshold: Vec<f64>`
    F64,
    /// `x <= threshold` with `threshold: Vec<f32>`
    F32,
}

#[derive(Clone, Copy)]
struct Node {
    threshold: f32,
    feature: u16,
    /// Which feature flags (`NAN`, `ZERO`) send the value to the default side
    missing: u8,
    default_left: bool,
    /// [right, left]
    children: [i32; 2],
}

const NAN: u8 = 1;
/// NaN or zero
const ZERO: u8 = 2;

pub struct Forest {
    nodes: Vec<Node>,
    leaves: Vec<f64>,
    roots: Vec<i32>,
    feature_count: usize,
    compare: Compare,
}

/// Trees walked at the same time
const WIDTH: usize = 8;
const MAX_FEATURES: usize = 1024;

impl Forest {
    /// `None` when the trees are inconsistent or use a feature index >= `feature_count`.
    pub fn new(trees: &[TreeJson], feature_count: usize, compare: Compare) -> Option<Self> {
        let mut forest = Forest { nodes: Vec::new(), leaves: Vec::new(), roots: Vec::new(), feature_count, compare };
        if feature_count > MAX_FEATURES {
            return None;
        }
        for tree in trees {
            let first_node = forest.nodes.len() as i32;
            let first_leaf = forest.leaves.len() as i32;
            let count = tree.feature.len();
            if count == 0 {
                forest.roots.push(!first_leaf);
                forest.leaves.push(tree.leaf.first().copied().unwrap_or(0.0));
                continue;
            }
            let lengths = [tree.threshold.len(), tree.left.len(), tree.right.len(), tree.default_left.len(), tree.missing.len()];
            if lengths.iter().any(|&length| length != count) {
                return None;
            }
            forest.roots.push(first_node);
            forest.leaves.extend(&tree.leaf);
            for n in 0..count {
                let child = |index: i32| {
                    let valid = if index >= 0 { (index as usize) < count } else { (!index as usize) < tree.leaf.len() };
                    valid.then_some(if index >= 0 { index + first_node } else { !(!index + first_leaf) })
                };
                if usize::from(tree.feature[n]) >= feature_count {
                    return None;
                }
                forest.nodes.push(Node {
                    threshold: match compare {
                        Compare::F64 => round_down(tree.threshold[n]),
                        Compare::F32 => tree.threshold[n] as f32,
                    },
                    feature: tree.feature[n],
                    missing: match tree.missing[n] {
                        2 => NAN,
                        1 => ZERO,
                        _ => 0,
                    },
                    default_left: tree.default_left[n],
                    children: [child(tree.right[n])?, child(tree.left[n])?],
                });
            }
        }
        Some(forest)
    }

    /// Sum of all tree values. `x` needs (at least) `feature_count` features.
    pub fn sum(&self, x: &[f32]) -> f64 {
        let x = &x[..self.feature_count];
        let mut values = [0f32; MAX_FEATURES];
        let mut flags = [0u8; MAX_FEATURES];
        for ((value, flag), &x) in values.iter_mut().zip(flags.iter_mut()).zip(x) {
            let zero = match self.compare {
                Compare::F64 => f64::from(x).abs() <= 1e-35,
                Compare::F32 => x.abs() <= 1e-35,
            };
            *value = if x.is_nan() { 0.0 } else { x };
            *flag = if x.is_nan() { NAN | ZERO } else if zero { ZERO } else { 0 };
        }
        let mut current = [0i32; WIDTH];
        // Like `Iterator::sum`, which starts with -0.0
        let mut sum = std::iter::empty::<f64>().sum::<f64>();
        for roots in self.roots.chunks(WIDTH) {
            let current = &mut current[..roots.len()];
            current.copy_from_slice(roots);
            let mut walking = true;
            while walking {
                walking = false;
                for index in current.iter_mut() {
                    if *index < 0 {
                        continue;
                    }
                    walking = true;
                    let node = &self.nodes[*index as usize];
                    let feature = usize::from(node.feature) % MAX_FEATURES;
                    let default = flags[feature] & node.missing != 0;
                    let left = (default & node.default_left) | (!default & (values[feature] <= node.threshold));
                    *index = node.children[usize::from(left)];
                }
            }
            for &index in current.iter() {
                sum += self.leaves[!index as usize];
            }
        }
        sum
    }

    /// `(1.0 / (1.0 + (-sum).exp())) as f32`
    pub fn probability(&self, x: &[f32]) -> f32 {
        (1.0 / (1.0 + (-self.sum(x)).exp())) as f32
    }
}

/// The largest f32 that isn't greater: `f64::from(x) <= value` is the same as `x <= round_down(value)`.
fn round_down(value: f64) -> f32 {
    let nearest = value as f32;
    if f64::from(nearest) > value {
        nearest.next_down()
    } else {
        nearest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(tree: &TreeJson, x: &[f32], compare: Compare) -> f64 {
        if tree.feature.is_empty() {
            return tree.leaf.first().copied().unwrap_or(0.0);
        }
        let mut node = 0i32;
        while node >= 0 {
            let n = node as usize;
            let mut v = x[usize::from(tree.feature[n])];
            let zero = if compare == Compare::F64 { f64::from(v).abs() <= 1e-35 } else { v.abs() <= 1e-35 };
            let go_default = match tree.missing[n] {
                2 => v.is_nan(),
                1 => v.is_nan() || zero,
                _ => false,
            };
            if tree.missing[n] != 2 && v.is_nan() {
                v = 0.0;
            }
            let left = if go_default {
                tree.default_left[n]
            } else if compare == Compare::F64 {
                f64::from(v) <= tree.threshold[n]
            } else {
                v <= tree.threshold[n] as f32
            };
            node = if left { tree.left[n] } else { tree.right[n] };
        }
        tree.leaf[!node as usize]
    }

    /// Every embedded model evaluates random inputs exactly like the plain loop.
    #[test]
    fn models_match_the_plain_loop() {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
        let mut boosters = 0;
        for entry in std::fs::read_dir(assets).unwrap().filter_map(|entry| entry.ok()) {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("ml_") || !name.ends_with("_model.json") {
                continue;
            }
            let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(entry.path()).unwrap()).unwrap();
            let candidates = json.as_object().unwrap().values().chain([&json]);
            for booster in candidates.filter_map(|value| BoosterJson::deserialize(value).ok()) {
                boosters += 1;
                let features = booster.trees.iter().flat_map(|tree| &tree.feature).max().map_or(1, |&max| usize::from(max) + 1);
                let thresholds: Vec<Vec<f64>> = (0..features)
                    .map(|feature| {
                        let nodes = booster.trees.iter().flat_map(|tree| tree.feature.iter().zip(&tree.threshold));
                        nodes.filter(|(f, _)| usize::from(**f) == feature).map(|(_, t)| *t).collect()
                    })
                    .collect();
                let mut seed = 0x9E37_79B9_7F4A_7C15u64;
                let mut random = |n: usize| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % n as u64) as usize
                };
                for compare in [Compare::F64, Compare::F32] {
                    let forest = Forest::new(&booster.trees, features, compare).unwrap();
                    for _ in 0..200 {
                        let x: Vec<f32> = (0..features)
                            .map(|feature| match random(10) {
                                0 => f32::NAN,
                                1 => 0.0,
                                2 => random(1000) as f32 - 300.0,
                                _ if thresholds[feature].is_empty() => 1.0,
                                // On and right next to thresholds
                                kind => {
                                    let t = thresholds[feature][random(thresholds[feature].len())] as f32;
                                    [t, t.next_up(), t.next_down()][kind % 3]
                                }
                            })
                            .collect();
                        let expected: f64 = booster.trees.iter().map(|tree| reference(tree, &x, compare)).sum();
                        assert_eq!(expected.to_bits(), forest.sum(&x).to_bits(), "{name}");
                    }
                }
            }
        }
        assert!(boosters >= 8, "{boosters}");
    }
}
