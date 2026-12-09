use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde::{Deserialize, Serialize};
use std::{env, fs, io::{self, Read}, path::Path};

const D: usize = 6;
const H: usize = 16;
const C: usize = 3;
const LABELS: [&str; C] = ["DirectCausal", "Confounded", "NeedsMoreResearch"];

#[derive(Serialize, Deserialize, Clone)]
pub struct Model {
    w1: Array2<f32>,
    b1: Array1<f32>,
    w2: Array2<f32>,
    b2: Array1<f32>,
}

fn softmax(logits: &Array2<f32>) -> Array2<f32> {
    let mut p = logits.clone();
    for mut r in p.axis_iter_mut(Axis(0)) {
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        r.mapv_inplace(|v| (v - m).exp());
        let s = r.sum().max(1e-12);
        r.mapv_inplace(|v| v / s);
    }
    p
}

impl Model {
    pub fn new() -> Self {
        Self {
            w1: Array2::from_shape_fn((H, D), |(r, c)| (((r * 17 + c * 31) % 29) as f32 - 14.0) * 0.04),
            b1: Array1::zeros(H),
            w2: Array2::from_shape_fn((C, H), |(r, c)| (((r * 13 + c * 23) % 19) as f32 - 9.0) * 0.06),
            b2: Array1::zeros(C),
        }
    }

    fn forward(&self, x: &Array2<f32>) -> (Array2<f32>, Array2<f32>, Array2<f32>) {
        let z1 = x.dot(&self.w1.t()) + &self.b1;
        let h = z1.mapv(|v| v.max(0.0));
        let p = softmax(&(h.dot(&self.w2.t()) + &self.b2));
        (z1, h, p)
    }

    pub fn probs(&self, x: &Array2<f32>) -> Array2<f32> {
        self.forward(x).2
    }

    pub fn step(&mut self, x: &Array2<f32>, y: &[usize], lr: f32) -> f32 {
        let n = x.nrows() as f32;
        let (z1, h, mut d) = self.forward(x);
        let loss = -y.iter().enumerate().map(|(i, &t)| d[[i, t]].max(1e-12).ln()).sum::<f32>() / n;
        y.iter().enumerate().for_each(|(i, &t)| d[[i, t]] -= 1.0);
        d /= n;
        let dz1 = d.dot(&self.w2) * z1.mapv(|v| (v > 0.0) as u8 as f32);
        self.w2 = &self.w2 - &(d.t().dot(&h) * lr);
        self.b2 = &self.b2 - &(d.sum_axis(Axis(0)) * lr);
        self.w1 = &self.w1 - &(dz1.t().dot(x) * lr);
        self.b1 = &self.b1 - &(dz1.sum_axis(Axis(0)) * lr);
        loss
    }

    pub fn fit(&mut self, x: &Array2<f32>, y: &[usize], epochs: usize, lr: f32) -> f32 {
        (0..epochs).map(|_| self.step(x, y, lr)).last().unwrap_or(0.0)
    }
}

pub fn rule(x: ArrayView1<f32>) -> usize {
    if x[3] > 0.6 {
        1
    } else if x[4] < 0.3 || x[5] < 0.3 {
        2
    } else if 0.35 * x[0] + 0.2 * x[1] + 0.15 * x[2] + 0.3 * x[4] > 0.5 {
        0
    } else {
        2
    }
}

pub fn synth(n: usize, seed: u64) -> (Array2<f32>, Vec<usize>) {
    let mut s = seed;
    let x = Array2::from_shape_fn((n, D), |_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 40) as f32 / 16777216.0
    });
    let y = x.axis_iter(Axis(0)).map(rule).collect();
    (x, y)
}

pub fn pretrained() -> Model {
    let (x, y) = synth(2048, 7);
    let mut m = Model::new();
    m.fit(&x, &y, 3000, 0.8);
    m
}

fn load(path: &str) -> Result<Model, String> {
    if Path::new(path).exists() {
        let s = fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&s).map_err(|e| format!("bad model file: {e}"))
    } else {
        let m = pretrained();
        save(&m, path)?;
        Ok(m)
    }
}

fn save(m: &Model, path: &str) -> Result<(), String> {
    fs::write(path, serde_json::to_string(m).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn recall(m: &Model, x: &Array2<f32>, y: &[usize]) -> (f32, [f32; C]) {
    let pred: Vec<usize> = m.probs(x).axis_iter(Axis(0)).map(argmax).collect();
    let mut hit = [0f32; C];
    let mut tot = [0f32; C];
    for (p, &t) in pred.iter().zip(y) {
        tot[t] += 1.0;
        hit[t] += (*p == t) as u8 as f32;
    }
    let acc = hit.iter().sum::<f32>() / y.len() as f32;
    (acc, [0, 1, 2].map(|i| hit[i] / tot[i].max(1.0)))
}

fn argmax(r: ArrayView1<f32>) -> usize {
    r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(2)
}

#[derive(Deserialize)]
struct ScoreReq {
    candidates: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct Rec {
    x: Vec<f32>,
    y: usize,
}

fn stdin() -> Result<String, String> {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
    Ok(s)
}

fn matrix(rows: Vec<Vec<f32>>) -> Result<Array2<f32>, String> {
    if let Some(bad) = rows.iter().position(|r| r.len() != D) {
        return Err(format!("row {bad} has {} features, expected {D}", rows[bad].len()));
    }
    let n = rows.len();
    let flat = rows.into_iter().flatten().map(|v| v.clamp(0.0, 1.0)).collect();
    Array2::from_shape_vec((n, D), flat).map_err(|e| e.to_string())
}

fn run(a: &[String]) -> Result<String, String> {
    let path = |i: usize| a.get(i).cloned().unwrap_or_else(|| "model.json".into());
    match a.first().map(String::as_str).unwrap_or("score") {
        "score" => {
            let s = stdin()?;
            if s.trim().is_empty() {
                return Ok("{\"scores\":[]}".into());
            }
            let req: ScoreReq = serde_json::from_str(&s).map_err(|e| format!("invalid request: {e}"))?;
            let x = matrix(req.candidates)?;
            let m = load(&path(1))?;
            let scores: Vec<_> = m
                .probs(&x)
                .axis_iter(Axis(0))
                .enumerate()
                .map(|(i, r)| serde_json::json!({
                    "index": i,
                    "p_direct_causal": r[0],
                    "p_confounded": r[1],
                    "p_needs_more_research": r[2],
                    "recommended_action": LABELS[argmax(r)],
                }))
                .collect();
            Ok(serde_json::json!({ "scores": scores }).to_string())
        }
        "train" => {
            let file = a.get(1).ok_or("usage: train <data.jsonl> [model.json]")?;
            let recs: Vec<Rec> = fs::read_to_string(file)
                .map_err(|e| e.to_string())?
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?;
            if recs.iter().any(|r| r.y >= C) {
                return Err(format!("label out of range, expected 0..{C}"));
            }
            let y: Vec<usize> = recs.iter().map(|r| r.y).collect();
            let x = matrix(recs.into_iter().map(|r| r.x).collect())?;
            let mut m = load(&path(2))?;
            let (sx, sy) = synth(256, 99);
            let (x, y) = (ndarray::concatenate(Axis(0), &[x.view(), sx.view()]).map_err(|e| e.to_string())?, [y, sy].concat());
            let loss = m.fit(&x, &y, 800, 0.3);
            save(&m, &path(2))?;
            Ok(serde_json::json!({ "trained_on": y.len(), "loss": loss }).to_string())
        }
        "eval" => {
            let (x, y) = synth(2000, 12345);
            let (acc, rec) = recall(&load(&path(1))?, &x, &y);
            Ok(serde_json::json!({ "accuracy": acc, "recall": rec }).to_string())
        }
        c => Err(format!("unknown command {c}")),
    }
}

fn main() {
    let a: Vec<String> = env::args().skip(1).collect();
    match run(&a) {
        Ok(s) => println!("{s}"),
        Err(e) => {
            println!("{}", serde_json::json!({ "error": e }));
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_rule_on_holdout() {
        let (x, y) = synth(2000, 555);
        let (acc, rec) = recall(&pretrained(), &x, &y);
        assert!(acc > 0.9, "acc {acc}");
        assert!(rec.iter().all(|r| *r > 0.8), "recall {rec:?}");
    }

    #[test]
    fn high_confounder_risk_never_direct() {
        let m = pretrained();
        let (mut x, _) = synth(500, 321);
        x.column_mut(3).fill(0.95);
        let direct = m.probs(&x).axis_iter(Axis(0)).filter(|r| argmax(*r) == 0).count();
        assert!(direct < 10, "{direct}");
    }

    #[test]
    fn neutral_vector_is_not_direct() {
        let x = Array2::from_elem((1, D), 0.5);
        assert_ne!(argmax(pretrained().probs(&x).row(0)), 0);
    }

    #[test]
    fn rejects_bad_width() {
        assert!(matrix(vec![vec![0.1; 5]]).is_err());
    }

    #[test]
    fn weights_roundtrip() {
        let m = pretrained();
        let back: Model = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        let (x, _) = synth(10, 1);
        assert_eq!(m.probs(&x), back.probs(&x));
    }
}
