//! The geometry behind [`super::cover`]: level-ray coverage and a garment's openings.

use std::collections::HashMap;

/// For each origin, whether every direction's ray hits a triangle of `tri` within `reach`
/// (Möller–Trumbore, either winding). The rays are level, so a triangle can only be hit from
/// an origin at a height it spans and within `reach` of it across: those pairs are found
/// from the origins sorted by height. Triangles are shared out over threads.
pub fn ray_hits(origins: &[[f64; 3]], dirs: &[[f64; 3]], tri: &[[[f64; 3]; 3]], reach: f64) -> Vec<bool> {
    assert!(dirs.iter().all(|d| d[1] == 0.0), "rays must be level");
    assert!(dirs.len() <= 32);
    let mut order: Vec<usize> = (0..origins.len()).collect();
    order.sort_by(|&a, &b| origins[a][1].total_cmp(&origins[b][1]));
    let oy: Vec<f64> = order.iter().map(|&i| origins[i][1]).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(tri.len().max(1));
    let per = tri.len().div_ceil(threads.max(1)).max(1);
    let masks: Vec<Vec<u32>> = std::thread::scope(|s| {
        let hs: Vec<_> = tri.chunks(per).map(|chunk| {
            let (order, oy) = (&order, &oy);
            s.spawn(move || {
                let mut m = vec![0u32; origins.len()];
                for t in chunk { hit_tri(t, origins, order, oy, dirs, reach, &mut m); }
                m
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let all = if dirs.len() == 32 { u32::MAX } else { (1u32 << dirs.len()) - 1 };
    (0..origins.len()).map(|i| masks.iter().fold(0, |a, m| a | m[i]) == all).collect()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

fn hit_tri(t: &[[f64; 3]; 3], origins: &[[f64; 3]], order: &[usize], oy: &[f64], dirs: &[[f64; 3]], reach: f64, m: &mut [u32]) {
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for a in 0..3 {
        lo[a] = t[0][a].min(t[1][a]).min(t[2][a]) - 1e-6;
        hi[a] = t[0][a].max(t[1][a]).max(t[2][a]) + 1e-6;
    }
    for a in [0, 2] { lo[a] -= reach; hi[a] += reach; }
    let first = oy.partition_point(|&y| y < lo[1]);
    let end = oy.partition_point(|&y| y <= hi[1]);
    let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
    for &oi in &order[first..end.max(first)] {
        let o = origins[oi];
        if !(o[0] >= lo[0] && o[0] <= hi[0] && o[2] >= lo[2] && o[2] <= hi[2]) { continue; }
        let t0 = sub(o, t[0]);
        let q = cross(t0, e1);
        for (k, &d) in dirs.iter().enumerate() {
            let p = cross(d, e2);
            let det = dot(e1, p);
            if det.abs() <= 1e-12 { continue; }
            let inv = 1.0 / det;
            let u = dot(t0, p) * inv;
            let v = dot(q, d) * inv;
            let tt = dot(e2, q) * inv;
            if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && tt > 0.0 && tt < reach { m[oi] |= 1 << k; }
        }
    }
}

/// Corners on the open edges of the triangles `tri` (indices into `pos`), from loops of at
/// least `open_min` corners only. Corners are welded by position (UV seams split vertices).
pub fn openings(pos: &[[f32; 3]], tri: &[[u32; 3]], open_min: usize) -> Vec<[f32; 3]> {
    let mut weld: HashMap<[i64; 3], u32> = HashMap::new();
    let mut first: Vec<u32> = Vec::new();   // per welded id: its first corner's vertex
    let wid: Vec<[u32; 3]> = tri.iter().map(|t| t.map(|v| {
        let key = pos[v as usize].map(|x| (x * 1e4).round_ties_even() as i64);
        *weld.entry(key).or_insert_with(|| { first.push(v); (first.len() - 1) as u32 })
    })).collect();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for w in &wid {
        for (a, b) in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    // Union-find over the open (once-used) edges.
    let mut parent: Vec<u32> = (0..first.len() as u32).collect();
    fn root(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x { p[x as usize] = p[p[x as usize] as usize]; x = p[x as usize]; }
        x
    }
    let mut on = vec![false; first.len()];
    for (&(a, b), &n) in &edges {
        if n != 1 { continue; }
        on[a as usize] = true;
        on[b as usize] = true;
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb { parent[ra as usize] = rb; }
    }
    let mut size: HashMap<u32, usize> = HashMap::new();
    for w in 0..first.len() as u32 {
        if on[w as usize] { *size.entry(root(&mut parent, w)).or_insert(0) += 1; }
    }
    (0..first.len() as u32)
        .filter(|&w| on[w as usize] && size[&root(&mut parent, w)] >= open_min)
        .map(|w| pos[first[w as usize] as usize])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIRS: usize = super::super::DIRS;

    fn dirs() -> Vec<[f64; 3]> {
        (0..DIRS).map(|i| { let a = i as f64 * (std::f64::consts::TAU / DIRS as f64); [a.cos(), 0.0, a.sin()] }).collect()
    }

    /// A closed square tube round the y axis, radius `r`, from y0 to y1: 4 sides of 2 triangles.
    fn tube(r: f64, y0: f64, y1: f64) -> Vec<[[f64; 3]; 3]> {
        let c = [[-r, -r], [r, -r], [r, r], [-r, r]];
        (0..4).flat_map(|i| {
            let (a, b) = (c[i], c[(i + 1) % 4]);
            let p = |q: [f64; 2], y| [q[0], y, q[1]];
            [[p(a, y0), p(b, y0), p(b, y1)], [p(a, y0), p(b, y1), p(a, y1)]]
        }).collect()
    }

    #[test]
    fn rays_hit_only_inside_the_tube_and_within_reach() {
        let t = tube(0.1, 0.0, 1.0);
        let o = [[0.0, 0.5, 0.0], [0.0, 1.5, 0.0], [0.5, 0.5, 0.0], [0.05, 0.5, 0.0]];
        assert_eq!(ray_hits(&o, &dirs(), &t, 0.3), vec![true, false, false, true]);
        // Too short to reach the walls from the centre.
        assert_eq!(ray_hits(&o[..1], &dirs(), &t, 0.05), vec![false]);
    }

    #[test]
    fn openings_finds_the_open_ends_of_a_tube_but_not_small_loops() {
        let pos: Vec<[f32; 3]> = tube(0.1, 0.0, 1.0).iter().flatten().map(|p| p.map(|x| x as f32)).collect();
        let tri: Vec<[u32; 3]> = (0..pos.len() as u32 / 3).map(|i| [i * 3, i * 3 + 1, i * 3 + 2]).collect();
        // Two open rims of 4 welded corners each.
        assert_eq!(openings(&pos, &tri, 4).len(), 8);
        assert!(openings(&pos, &tri, 5).is_empty());
    }
}
