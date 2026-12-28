use macroquad::prelude::*;
use std::f32::consts::PI;

const H: f32 = 1.0 / 240.0;

fn cross(a: Vec2, b: Vec2) -> f32 { a.x * b.y - a.y * b.x }
fn cross_sv(s: f32, v: Vec2) -> Vec2 { vec2(-s * v.y, s * v.x) }
fn rot(v: Vec2, a: f32) -> Vec2 {
    let (s, c) = a.sin_cos();
    vec2(c * v.x - s * v.y, s * v.x + c * v.y)
}
fn rnd(a: f32, b: f32) -> f32 { macroquad::rand::gen_range(a, b) }

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> Color {
    let h = h.rem_euclid(1.0);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = match (h * 6.0) as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color::new(r + m, g + m, b + m, 1.0)
}

struct Particle { p: Vec2, v: Vec2, life: f32, col: Color }

fn burst(parts: &mut Vec<Particle>, p: Vec2, n: usize, speed: f32, col: Color) {
    for _ in 0..n {
        let a = rnd(0.0, 2.0 * PI);
        let s = rnd(0.2, 1.0) * speed;
        parts.push(Particle { p, v: vec2(a.cos() * s, a.sin() * s), life: rnd(0.4, 1.0), col });
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shape { Circle(f32), Box(f32, f32) }

#[derive(Clone)]
struct Body {
    pos: Vec2, vel: Vec2, angle: f32, omega: f32,
    mass: f32, inv_mass: f32, inv_i: f32,
    shape: Shape, e: f32, mu: f32, color: Color,
    trail: Vec<Vec2>, force: Vec2, torque: f32,
}

impl Body {
    fn new(pos: Vec2, shape: Shape, density: f32, is_static: bool, color: Color) -> Self {
        let (m, i) = match shape {
            Shape::Circle(r) => { let m = density * PI * r * r; (m, 0.5 * m * r * r) }
            Shape::Box(w, h) => { let m = density * 4.0 * w * h; (m, m * (4.0 * w * w + 4.0 * h * h) / 12.0) }
        };
        Body {
            pos, vel: Vec2::ZERO, angle: 0.0, omega: 0.0, mass: m,
            inv_mass: if is_static { 0.0 } else { 1.0 / m },
            inv_i: if is_static { 0.0 } else { 1.0 / i },
            shape, e: 0.3, mu: 0.5, color, trail: vec![], force: Vec2::ZERO, torque: 0.0,
        }
    }
    fn radius(&self) -> f32 {
        match self.shape { Shape::Circle(r) => r, Shape::Box(w, h) => (w * w + h * h).sqrt() }
    }
    fn half(&self) -> (f32, f32) {
        match self.shape { Shape::Box(w, h) => (w, h), Shape::Circle(r) => (r, r) }
    }
    fn world(&self, l: Vec2) -> Vec2 { self.pos + rot(l, self.angle) }
    fn local(&self, w: Vec2) -> Vec2 { rot(w - self.pos, -self.angle) }
    fn verts(&self) -> [Vec2; 4] {
        let (w, h) = self.half();
        [self.world(vec2(-w, -h)), self.world(vec2(w, -h)), self.world(vec2(w, h)), self.world(vec2(-w, h))]
    }
    fn contains(&self, p: Vec2, eps: f32) -> bool {
        match self.shape {
            Shape::Circle(r) => (p - self.pos).length() <= r + eps,
            Shape::Box(w, h) => { let l = self.local(p); l.x.abs() <= w + eps && l.y.abs() <= h + eps }
        }
    }
}

type Manifold = Option<(Vec2, Vec<(Vec2, f32)>)>;

fn circle_circle(a: &Body, b: &Body) -> Manifold {
    let (ra, rb) = (a.radius(), b.radius());
    let d = b.pos - a.pos;
    let dist = d.length();
    if dist >= ra + rb { return None; }
    let n = if dist > 1e-6 { d / dist } else { vec2(0.0, 1.0) };
    Some((n, vec![(a.pos + n * ra, ra + rb - dist)]))
}

// returns normal pointing from the circle to the box
fn circle_box(c: &Body, bx: &Body) -> Manifold {
    let r = c.radius();
    let (hw, hh) = bx.half();
    let l = bx.local(c.pos);
    let cl = vec2(l.x.clamp(-hw, hw), l.y.clamp(-hh, hh));
    let d = l - cl;
    let n_local: Vec2;
    let depth: f32;
    let pt_local: Vec2;
    if d.length_squared() > 1e-10 {
        let dist = d.length();
        if dist >= r { return None; }
        n_local = d / dist; depth = r - dist; pt_local = cl;
    } else {
        let dx = hw - l.x.abs();
        let dy = hh - l.y.abs();
        if dx < dy {
            let s = if l.x >= 0.0 { 1.0 } else { -1.0 };
            n_local = vec2(s, 0.0); pt_local = vec2(s * hw, l.y); depth = dx + r;
        } else {
            let s = if l.y >= 0.0 { 1.0 } else { -1.0 };
            n_local = vec2(0.0, s); pt_local = vec2(l.x, s * hh); depth = dy + r;
        }
    }
    let n = rot(n_local, bx.angle); // box -> circle
    Some((-n, vec![(bx.world(pt_local), depth)]))
}

fn box_box(a: &Body, b: &Body) -> Manifold {
    let va = a.verts();
    let vb = b.verts();
    let axes = [
        rot(vec2(1.0, 0.0), a.angle), rot(vec2(0.0, 1.0), a.angle),
        rot(vec2(1.0, 0.0), b.angle), rot(vec2(0.0, 1.0), b.angle),
    ];
    let mut best = f32::MAX;
    let mut bn = Vec2::ZERO;
    for ax in axes {
        let (mut amin, mut amax, mut bmin, mut bmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for v in va { let p = v.dot(ax); amin = amin.min(p); amax = amax.max(p); }
        for v in vb { let p = v.dot(ax); bmin = bmin.min(p); bmax = bmax.max(p); }
        let o = amax.min(bmax) - amin.max(bmin);
        if o <= 0.0 { return None; }
        if o < best { best = o; bn = ax; }
    }
    if bn.dot(b.pos - a.pos) < 0.0 { bn = -bn; }
    let mut pts = vec![];
    for v in va { if b.contains(v, 0.5) { pts.push((v, best)); } }
    for v in vb { if a.contains(v, 0.5) { pts.push((v, best)); } }
    if pts.is_empty() { pts.push(((a.pos + b.pos) * 0.5, best)); }
    Some((bn, pts))
}

fn collide(a: &Body, b: &Body) -> Manifold {
    match (a.shape, b.shape) {
        (Shape::Circle(_), Shape::Circle(_)) => circle_circle(a, b),
        (Shape::Circle(_), Shape::Box(..)) => circle_box(a, b),
        (Shape::Box(..), Shape::Circle(_)) => circle_box(b, a).map(|(n, p)| (-n, p)),
        _ => box_box(a, b),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind { Spring, Rod }

#[derive(Clone)]
struct Link { kind: Kind, a: usize, b: usize, la: Vec2, lb: Vec2, rest: f32, k: f32, c: f32 }

struct Cp { a: usize, b: usize, n: Vec2, ra: Vec2, rb: Vec2, bounce: f32, kn: f32, kt: f32, accn: f32, acct: f32, mu: f32, depth: f32 }

fn impulse(b: &mut Body, j: Vec2, r: Vec2) {
    b.vel += j * b.inv_mass;
    b.omega += b.inv_i * cross(r, j);
}

fn relv(bodies: &[Body], c: &Cp) -> Vec2 {
    let a = &bodies[c.a];
    let b = &bodies[c.b];
    b.vel + cross_sv(b.omega, c.rb) - a.vel - cross_sv(a.omega, c.ra)
}

struct World {
    bodies: Vec<Body>, links: Vec<Link>, gravity: Vec2, wind: f32,
    grab: Option<(usize, Vec2)>, mouse: Vec2, w: f32, h: f32,
}

impl World {
    fn new() -> Self {
        World { bodies: vec![], links: vec![], gravity: vec2(0.0, 900.0), wind: 0.0, grab: None, mouse: Vec2::ZERO, w: screen_width(), h: screen_height() }
    }

    fn reset(&mut self) {
        self.bodies.clear(); self.links.clear(); self.grab = None;
        self.w = screen_width(); self.h = screen_height();
        let (w, h) = (self.w, self.h);
        let col = Color::from_rgba(60, 64, 80, 255);
        let t = 40.0;
        self.add(Body::new(vec2(w / 2.0, h + t - 10.0), Shape::Box(w, t), 1.0, true, col));
        self.add(Body::new(vec2(w / 2.0, -t + 10.0), Shape::Box(w, t), 1.0, true, col));
        self.add(Body::new(vec2(-t + 10.0, h / 2.0), Shape::Box(t, h), 1.0, true, col));
        self.add(Body::new(vec2(w + t - 10.0, h / 2.0), Shape::Box(t, h), 1.0, true, col));
    }

    fn add(&mut self, b: Body) -> usize { self.bodies.push(b); self.bodies.len() - 1 }

    fn pick(&self, p: Vec2) -> Option<usize> {
        (0..self.bodies.len()).rev().find(|&i| self.bodies[i].contains(p, 0.0) && i >= 4)
    }

    fn remove(&mut self, i: usize) {
        self.bodies.remove(i);
        self.links.retain(|l| l.a != i && l.b != i);
        for l in self.links.iter_mut() {
            if l.a > i { l.a -= 1; }
            if l.b > i { l.b -= 1; }
        }
        self.grab = None;
    }

    fn spawn_random(&mut self, p: Vec2, v: Vec2) {
        let s = rnd(8.0, 22.0);
        let col = hsl_to_rgb(rnd(0.0, 1.0), 0.7, 0.55);
        let mut b = if rnd(0.0, 1.0) < 0.5 {
            Body::new(p, Shape::Circle(s), 0.001, false, col)
        } else {
            Body::new(p, Shape::Box(s, s * rnd(0.6, 1.4)), 0.001, false, col)
        };
        b.vel = v;
        b.omega = rnd(-5.0, 5.0);
        b.e = 0.5;
        self.add(b);
        while self.bodies.len() > 260 { self.remove(4); }
    }

    fn link(&mut self, kind: Kind, a: usize, b: usize, pa: Vec2, pb: Vec2) {
        let la = self.bodies[a].local(pa);
        let lb = self.bodies[b].local(pb);
        let rest = (pb - pa).length().max(5.0);
        self.links.push(Link { kind, a, b, la, lb, rest, k: 300.0, c: 4.0 });
    }

    fn rod_between_centers(&mut self, a: usize, b: usize) {
        let pa = self.bodies[a].pos; let pb = self.bodies[b].pos;
        self.link(Kind::Rod, a, b, pa, pb);
    }

    fn blast(&mut self, c: Vec2) {
        let radius = 280.0;
        for b in self.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
            let d = b.pos - c;
            let dist = d.length().max(1.0);
            if dist < radius {
                let f = 1.0 - dist / radius;
                b.vel += d / dist * 1100.0 * f;
                b.omega += rnd(-8.0, 8.0) * f;
            }
        }
    }

    fn energy(&self) -> (f32, f32, f32, Vec2) {
        let (mut ke, mut pe, mut el, mut p) = (0.0, 0.0, 0.0, Vec2::ZERO);
        for b in self.bodies.iter().filter(|b| b.inv_mass > 0.0) {
            ke += 0.5 * b.mass * b.vel.length_squared() + 0.5 * (1.0 / b.inv_i) * b.omega * b.omega;
            pe += -b.mass * self.gravity.dot(b.pos - vec2(0.0, self.h));
            p += b.vel * b.mass;
        }
        for l in self.links.iter().filter(|l| l.kind == Kind::Spring) {
            let d = self.bodies[l.b].world(l.lb) - self.bodies[l.a].world(l.la);
            el += 0.5 * l.k * (d.length() - l.rest).powi(2);
        }
        (ke, pe, el, p)
    }

    fn step(&mut self, h: f32) {
        let g = self.gravity;
        let wind = self.wind;
        // 1. forces
        for b in self.bodies.iter_mut() {
            b.force = Vec2::ZERO; b.torque = 0.0;
            if b.inv_mass > 0.0 {
                b.force += g * b.mass;
                if wind != 0.0 { b.force += (vec2(wind, 0.0) - b.vel) * 0.02 * b.radius(); }
            }
        }
        let links = self.links.clone();
        for l in links.iter().filter(|l| l.kind == Kind::Spring) {
            let pa = self.bodies[l.a].world(l.la);
            let pb = self.bodies[l.b].world(l.lb);
            let d = pb - pa;
            let len = d.length();
            if len < 1e-4 { continue; }
            let n = d / len;
            let ra = pa - self.bodies[l.a].pos;
            let rb = pb - self.bodies[l.b].pos;
            let va = self.bodies[l.a].vel + cross_sv(self.bodies[l.a].omega, ra);
            let vb = self.bodies[l.b].vel + cross_sv(self.bodies[l.b].omega, rb);
            let f = n * (l.k * (len - l.rest) + l.c * (vb - va).dot(n));
            self.bodies[l.a].force += f; self.bodies[l.a].torque += cross(ra, f);
            self.bodies[l.b].force -= f; self.bodies[l.b].torque -= cross(rb, f);
        }
        if let Some((i, lp)) = self.grab {
            let b = &mut self.bodies[i];
            let p = b.world(lp);
            let r = p - b.pos;
            let v = b.vel + cross_sv(b.omega, r);
            let f = ((self.mouse - p) * 80.0 - v * 8.0) * b.mass;
            b.force += f; b.torque += cross(r, f);
        }
        // 2. integrate velocities
        for b in self.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
            b.vel += b.force * b.inv_mass * h;
            b.omega += b.torque * b.inv_i * h;
            b.vel /= 1.0 + 0.05 * h;
            b.omega /= 1.0 + 0.1 * h;
        }
        // 3. contacts
        let mut cps: Vec<Cp> = vec![];
        let n_b = self.bodies.len();
        for i in 0..n_b {
            for j in (i + 1)..n_b {
                let (a, b) = (&self.bodies[i], &self.bodies[j]);
                if a.inv_mass == 0.0 && b.inv_mass == 0.0 { continue; }
                if (a.pos - b.pos).length() > a.radius() + b.radius() { continue; }
                if let Some((n, pts)) = collide(a, b) {
                    let np = pts.len() as f32;
                    let t = vec2(-n.y, n.x);
                    for (p, depth) in pts {
                        let ra = p - a.pos; let rb = p - b.pos;
                        let rv = b.vel + cross_sv(b.omega, rb) - a.vel - cross_sv(a.omega, ra);
                        let vn0 = rv.dot(n);
                        let e = a.e.min(b.e);
                        let bounce = if vn0 < -40.0 { -e * vn0 } else { 0.0 };
                        let kn = a.inv_mass + b.inv_mass + cross(ra, n).powi(2) * a.inv_i + cross(rb, n).powi(2) * b.inv_i;
                        let kt = a.inv_mass + b.inv_mass + cross(ra, t).powi(2) * a.inv_i + cross(rb, t).powi(2) * b.inv_i;
                        cps.push(Cp { a: i, b: j, n, ra, rb, bounce, kn, kt, accn: 0.0, acct: 0.0, mu: (a.mu * b.mu).sqrt(), depth: depth / np });
                    }
                }
            }
        }
        // 4. solve
        for _ in 0..10 {
            for l in links.iter().filter(|l| l.kind == Kind::Rod) {
                let pa = self.bodies[l.a].world(l.la);
                let pb = self.bodies[l.b].world(l.lb);
                let d = pb - pa;
                let len = d.length();
                if len < 1e-4 { continue; }
                let n = d / len;
                let ra = pa - self.bodies[l.a].pos;
                let rb = pb - self.bodies[l.b].pos;
                let (a, b) = (&self.bodies[l.a], &self.bodies[l.b]);
                let rel = (b.vel + cross_sv(b.omega, rb) - a.vel - cross_sv(a.omega, ra)).dot(n);
                let k = a.inv_mass + b.inv_mass + cross(ra, n).powi(2) * a.inv_i + cross(rb, n).powi(2) * b.inv_i;
                if k <= 0.0 { continue; }
                let lam = -(rel + 0.2 / h * (len - l.rest)) / k;
                let j = n * lam;
                impulse(&mut self.bodies[l.a], -j, ra);
                impulse(&mut self.bodies[l.b], j, rb);
            }
            for c in cps.iter_mut() {
                let t = vec2(-c.n.y, c.n.x);
                let rv = relv(&self.bodies, c);
                let lam = -rv.dot(t) / c.kt;
                let maxf = c.mu * c.accn;
                let new = (c.acct + lam).clamp(-maxf, maxf);
                let d = new - c.acct; c.acct = new;
                let j = t * d;
                impulse(&mut self.bodies[c.a], -j, c.ra);
                impulse(&mut self.bodies[c.b], j, c.rb);

                let rv = relv(&self.bodies, c);
                let lam = -(rv.dot(c.n) - c.bounce) / c.kn;
                let new = (c.accn + lam).max(0.0);
                let d = new - c.accn; c.accn = new;
                let j = c.n * d;
                impulse(&mut self.bodies[c.a], -j, c.ra);
                impulse(&mut self.bodies[c.b], j, c.rb);
            }
        }
        // 5. integrate positions
        for b in self.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
            b.pos += b.vel * h;
            b.angle += b.omega * h;
        }
        // 6. positional correction
        for c in cps.iter() {
            let (ima, imb) = (self.bodies[c.a].inv_mass, self.bodies[c.b].inv_mass);
            let corr = (c.depth - 0.5).max(0.0) * 0.2 / (ima + imb);
            self.bodies[c.a].pos -= c.n * corr * ima;
            self.bodies[c.b].pos += c.n * corr * imb;
        }
    }

    // ---------- preset scenes ----------
    fn anchor(&mut self, p: Vec2) -> usize {
        self.add(Body::new(p, Shape::Circle(3.0), 1.0, true, GRAY))
    }

    fn pyramid(&mut self, x: f32, y: f32) {
        let s = 16.0;
        for row in 0..9 {
            for i in 0..(9 - row) {
                let px = x + (i as f32 - (8 - row) as f32 / 2.0) * (s * 2.05);
                let py = y - row as f32 * (s * 2.02) - s;
                let mut b = Body::new(vec2(px, py), Shape::Box(s, s), 0.001, false, hsl_to_rgb(0.55 + row as f32 * 0.04, 0.6, 0.55));
                b.mu = 0.6; b.e = 0.1;
                self.add(b);
            }
        }
    }

    fn tower(&mut self, x: f32, y: f32) {
        let s = 14.0;
        for row in 0..14 {
            for col in 0..2 {
                let px = x + (col as f32 - 0.5) * (s * 2.05);
                let py = y - row as f32 * (s * 2.02) - s;
                let mut b = Body::new(vec2(px, py), Shape::Box(s, s), 0.001, false, hsl_to_rgb(row as f32 / 14.0, 0.75, 0.55));
                b.mu = 0.6; b.e = 0.1;
                self.add(b);
            }
        }
    }

    fn chain(&mut self, x: f32, y: f32) {
        let mut prev = self.anchor(vec2(x, y));
        for i in 1..=14 {
            let mut b = Body::new(vec2(x + i as f32 * 20.0, y), Shape::Circle(7.0), 0.002, false, hsl_to_rgb(i as f32 / 14.0, 0.7, 0.55));
            b.e = 0.1;
            let idx = self.add(b);
            self.rod_between_centers(prev, idx);
            prev = idx;
        }
    }

    fn cradle(&mut self, x: f32, y: f32) {
        let (r, len) = (20.0, 260.0);
        for i in 0..5 {
            let ax = x + (i as f32 - 2.0) * (2.0 * r + 0.5);
            let an = self.anchor(vec2(ax, y));
            let mut b = Body::new(vec2(ax, y + len), Shape::Circle(r), 0.004, false, hsl_to_rgb(0.08, 0.1, 0.8));
            b.e = 1.0; b.mu = 0.0;
            if i == 0 {
                let ang = 0.9_f32;
                b.pos = vec2(ax - len * ang.sin(), y + len * ang.cos());
            }
            let idx = self.add(b);
            self.rod_between_centers(an, idx);
        }
    }

    fn double_pendulum(&mut self, x: f32, y: f32) {
        let an = self.anchor(vec2(x, y));
        let mut b1 = Body::new(vec2(x + 120.0, y), Shape::Circle(14.0), 0.004, false, ORANGE);
        b1.e = 0.5;
        let i1 = self.add(b1);
        let mut b2 = Body::new(vec2(x + 240.0, y - 5.0), Shape::Circle(14.0), 0.004, false, SKYBLUE);
        b2.e = 0.5;
        let i2 = self.add(b2);
        self.rod_between_centers(an, i1);
        self.rod_between_centers(i1, i2);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tool { Drag, Circle, Box, Spring, Rod, Plank, Blast, Delete }

fn draw_world(w: &World, vectors: bool) {
    for b in w.bodies.iter() {
        if b.inv_mass > 0.0 && b.trail.len() > 2 {
            for k in 1..b.trail.len() {
                let a = k as f32 / b.trail.len() as f32;
                let col = Color::new(b.color.r, b.color.g, b.color.b, a * 0.35);
                draw_line(b.trail[k - 1].x, b.trail[k - 1].y, b.trail[k].x, b.trail[k].y, 2.0, col);
            }
        }
    }
    for l in w.links.iter() {
        let pa = w.bodies[l.a].world(l.la);
        let pb = w.bodies[l.b].world(l.lb);
        match l.kind {
            Kind::Rod => draw_line(pa.x, pa.y, pb.x, pb.y, 3.0, LIGHTGRAY),
            Kind::Spring => {
                let d = pb - pa;
                let len = d.length().max(1.0);
                let n = d / len;
                let p = vec2(-n.y, n.x);
                let mut last = pa;
                let segs = 14;
                for s in 1..=segs {
                    let t = s as f32 / segs as f32;
                    let off = if s == segs { 0.0 } else if s % 2 == 0 { 7.0 } else { -7.0 };
                    let pt = pa + d * t + p * off;
                    draw_line(last.x, last.y, pt.x, pt.y, 2.0, YELLOW);
                    last = pt;
                }
            }
        }
    }
    for b in w.bodies.iter() {
        match b.shape {
            Shape::Circle(r) => {
                draw_circle(b.pos.x, b.pos.y, r, b.color);
                draw_circle_lines(b.pos.x, b.pos.y, r, 2.0, WHITE);
                let e = b.pos + rot(vec2(r, 0.0), b.angle);
                draw_line(b.pos.x, b.pos.y, e.x, e.y, 2.0, Color::new(0.0, 0.0, 0.0, 0.6));
            }
            Shape::Box(..) => {
                let v = b.verts();
                draw_triangle(v[0], v[1], v[2], b.color);
                draw_triangle(v[0], v[2], v[3], b.color);
                for k in 0..4 {
                    let (p, q) = (v[k], v[(k + 1) % 4]);
                    draw_line(p.x, p.y, q.x, q.y, 2.0, WHITE);
                }
            }
        }
        if vectors && b.inv_mass > 0.0 {
            let e = b.pos + b.vel * 0.15;
            draw_line(b.pos.x, b.pos.y, e.x, e.y, 2.0, GREEN);
        }
    }
}

fn window_conf() -> Conf {
    Conf { window_title: "Rust Physics Sandbox".into(), window_width: 1280, window_height: 720, ..Default::default() }
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut w = World::new();
    w.reset();
    let mut tool = Tool::Drag;
    let mut paused = false;
    let mut slow = false;
    let mut vectors = false;
    let mut size = 20.0_f32;
    let mut spawn_angle = 0.0_f32;
    let mut first: Option<(usize, Vec2)> = None;
    let mut acc = 0.0_f32;
    let mut gmode = 0;
    let mut parts: Vec<Particle> = vec![];
    let mut fountain = false;
    let mut fountain_t = 0.0_f32;

    loop {
        let (mx, my) = mouse_position();
        let m = vec2(mx, my);
        w.mouse = m;
        let dt = get_frame_time().min(0.05);

        // Pi mode (I): runs until Esc, then the sandbox continues
        if is_key_pressed(KeyCode::I) {
            pi_mode().await;
            w.grab = None;
            next_frame().await;
            continue;
        }

        // keys
        let keys = [
            (KeyCode::Key1, Tool::Drag), (KeyCode::Key2, Tool::Circle), (KeyCode::Key3, Tool::Box),
            (KeyCode::Key4, Tool::Spring), (KeyCode::Key5, Tool::Rod), (KeyCode::Key6, Tool::Plank),
            (KeyCode::Key7, Tool::Blast), (KeyCode::Key8, Tool::Delete),
        ];
        for (k, t) in keys { if is_key_pressed(k) { tool = t; first = None; } }
        if is_key_pressed(KeyCode::Space) { paused = !paused; }
        if is_key_pressed(KeyCode::T) { slow = !slow; }
        if is_key_pressed(KeyCode::V) { vectors = !vectors; }
        if is_key_pressed(KeyCode::C) { w.reset(); first = None; }
        if is_key_pressed(KeyCode::Q) { spawn_angle -= 0.2; }
        if is_key_pressed(KeyCode::E) { spawn_angle += 0.2; }
        if is_key_pressed(KeyCode::W) { w.wind = if w.wind == 0.0 { 400.0 } else if w.wind > 0.0 { -400.0 } else { 0.0 }; }
        if is_key_pressed(KeyCode::G) {
            gmode = (gmode + 1) % 4;
            w.gravity = match gmode { 0 => vec2(0.0, 900.0), 1 => vec2(0.0, -900.0), 2 => vec2(0.0, 0.0), _ => vec2(0.0, 90.0) };
        }
        if is_key_pressed(KeyCode::P) { w.pyramid(w.w * 0.5, w.h - 30.0); }
        if is_key_pressed(KeyCode::U) { w.tower(w.w * 0.5, w.h - 30.0); }
        if is_key_pressed(KeyCode::H) { w.chain(w.w * 0.3, 120.0); }
        if is_key_pressed(KeyCode::N) { w.cradle(w.w * 0.5, 100.0); }
        if is_key_pressed(KeyCode::D) { w.double_pendulum(w.w * 0.5, 200.0); }
        if is_key_pressed(KeyCode::F) { fountain = !fountain; }
        if is_key_pressed(KeyCode::R) {
            for _ in 0..25 {
                let p = vec2(rnd(40.0, w.w - 40.0), rnd(30.0, 120.0));
                w.spawn_random(p, vec2(rnd(-100.0, 100.0), rnd(0.0, 200.0)));
            }
        }
        if is_key_pressed(KeyCode::Backspace) || is_key_pressed(KeyCode::Delete) {
            if let Some(i) = w.pick(m) { w.remove(i); first = None; }
        }
        let wheel = mouse_wheel().1;
        if wheel != 0.0 { size = (size * (1.0 + wheel.signum() * 0.1)).clamp(6.0, 120.0); }

        // magnet (hold M) / repel (hold K)
        let pull = if is_key_down(KeyCode::M) { 1.0 } else if is_key_down(KeyCode::K) { -1.0 } else { 0.0 };
        if pull != 0.0 && !paused {
            for b in w.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
                let d = m - b.pos;
                let dist = d.length().max(20.0);
                b.vel += d / dist * 1800.0 * pull * dt;
            }
        }

        // fountain
        if fountain && !paused {
            fountain_t += dt;
            while fountain_t > 0.06 {
                fountain_t -= 0.06;
                w.spawn_random(m, vec2(rnd(-150.0, 150.0), rnd(-700.0, -450.0)));
            }
        }

        // cannon (right-click)
        if is_mouse_button_pressed(MouseButton::Right) {
            let muzzle = vec2(30.0, w.h - 30.0);
            let dir = (m - muzzle).normalize_or_zero();
            let mut b = Body::new(muzzle, Shape::Circle(14.0), 0.006, false, ORANGE);
            b.vel = dir * 1400.0;
            b.e = 0.4;
            w.add(b);
            burst(&mut parts, muzzle + dir * 20.0, 25, 300.0, ORANGE);
        }

        // left mouse
        if is_mouse_button_pressed(MouseButton::Left) {
            match tool {
                Tool::Drag => {
                    if let Some(i) = w.pick(m) {
                        if w.bodies[i].inv_mass > 0.0 { w.grab = Some((i, w.bodies[i].local(m))); }
                    }
                }
                Tool::Circle => {
                    let mut b = Body::new(m, Shape::Circle(size), 0.001, false, hsl_to_rgb(rnd(0.0, 1.0), 0.7, 0.55));
                    b.e = 0.6;
                    w.add(b);
                }
                Tool::Box => {
                    let mut b = Body::new(m, Shape::Box(size, size * rnd(0.6, 1.4)), 0.001, false, hsl_to_rgb(rnd(0.0, 1.0), 0.7, 0.55));
                    b.angle = spawn_angle;
                    w.add(b);
                }
                Tool::Plank => {
                    let mut b = Body::new(m, Shape::Box(size * 3.0, 8.0), 1.0, true, Color::from_rgba(90, 100, 130, 255));
                    b.angle = spawn_angle;
                    w.add(b);
                }
                Tool::Blast => {
                    w.blast(m);
                    burst(&mut parts, m, 60, 600.0, Color::new(1.0, 0.6, 0.2, 1.0));
                }
                Tool::Delete => {
                    if let Some(i) = w.pick(m) {
                        let c = w.bodies[i].color;
                        let p = w.bodies[i].pos;
                        w.remove(i);
                        burst(&mut parts, p, 15, 250.0, c);
                        first = None;
                    }
                }
                Tool::Spring | Tool::Rod => {
                    if let Some(i) = w.pick(m) {
                        match first {
                            None => first = Some((i, m)),
                            Some((a, pa)) => {
                                if a != i {
                                    let kind = if tool == Tool::Spring { Kind::Spring } else { Kind::Rod };
                                    w.link(kind, a, i, pa, m);
                                }
                                first = None;
                            }
                        }
                    } else { first = None; }
                }
            }
        }
        if is_mouse_button_released(MouseButton::Left) { w.grab = None; }

        // simulate
        if !paused {
            acc += dt * if slow { 0.2 } else { 1.0 };
            let mut n = 0;
            while acc >= H && n < 10 { w.step(H); acc -= H; n += 1; }
            if n == 10 { acc = 0.0; }
            for b in w.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
                b.trail.push(b.pos);
                if b.trail.len() > 50 { b.trail.remove(0); }
            }
        }

        // particles
        for p in parts.iter_mut() {
            p.p += p.v * dt;
            p.v.y += 300.0 * dt;
            p.life -= dt;
        }
        parts.retain(|p| p.life > 0.0);

        // draw
        clear_background(Color::from_rgba(18, 20, 28, 255));
        draw_world(&w, vectors);
        for p in parts.iter() {
            draw_circle(p.p.x, p.p.y, 3.0, Color::new(p.col.r, p.col.g, p.col.b, p.life.min(1.0)));
        }
        draw_circle(30.0, w.h - 30.0, 10.0, DARKGRAY);
        if let Some((_, pa)) = first { draw_line(pa.x, pa.y, mx, my, 1.5, YELLOW); }
        if let Some((i, lp)) = w.grab {
            let p = w.bodies[i].world(lp);
            draw_line(p.x, p.y, mx, my, 2.0, RED);
        }
        match tool {
            Tool::Circle => draw_circle_lines(mx, my, size, 1.5, WHITE),
            Tool::Box | Tool::Plank => {
                let (hw, hh) = if tool == Tool::Plank { (size * 3.0, 8.0) } else { (size, size) };
                let c = [vec2(-hw, -hh), vec2(hw, -hh), vec2(hw, hh), vec2(-hw, hh)].map(|v| m + rot(v, spawn_angle));
                for k in 0..4 { draw_line(c[k].x, c[k].y, c[(k + 1) % 4].x, c[(k + 1) % 4].y, 1.5, WHITE); }
            }
            Tool::Blast => draw_circle_lines(mx, my, 280.0, 1.0, Color::new(1.0, 0.5, 0.2, 0.5)),
            Tool::Delete => draw_circle_lines(mx, my, 12.0, 2.0, RED),
            _ => {}
        }
        if pull != 0.0 {
            draw_circle_lines(mx, my, 40.0, 2.0, if pull > 0.0 { SKYBLUE } else { PINK });
        }

        let (ke, pe, el, p) = w.energy();
        let names = ["Drag", "Circle", "Box", "Spring", "Rod", "Static plank", "Blast", "Delete"];
        let ti = [Tool::Drag, Tool::Circle, Tool::Box, Tool::Spring, Tool::Rod, Tool::Plank, Tool::Blast, Tool::Delete].iter().position(|t| *t == tool).unwrap();
        let gname = ["down", "up", "zero-g", "moon"][gmode];
        let lines = [
            format!("Tool: {}   (1 Drag 2 Circle 3 Box 4 Spring 5 Rod 6 Plank 7 Blast 8 Delete)", names[ti]),
            "Right-click: CANNON | Backspace: delete under mouse | Wheel: size | Q/E: rotate | Space: pause | T: slow-mo | V: arrows".to_string(),
            "G: gravity | W: wind | C: clear | P: pyramid | U: tower | H: chain | N: cradle | D: double pendulum".to_string(),
            format!("R: rain | F: fountain ({}) | hold M: magnet | hold K: repel", if fountain { "ON" } else { "off" }),
            "I: PI MODE (collision counter that computes pi)".to_string(),
            format!("Gravity: {}   Wind: {:.0}   Bodies: {}   FPS: {}", gname, w.wind, w.bodies.len() - 4, get_fps()),
            format!("Kinetic: {:.0}  Potential: {:.0}  Elastic: {:.0}  Total: {:.0}  |Momentum|: {:.0}", ke, pe, el, ke + pe + el, p.length()),
        ];
        for (i, l) in lines.iter().enumerate() {
            draw_text(l, 12.0, 22.0 + i as f32 * 20.0, 20.0, WHITE);
        }
        next_frame().await;
    }
}

async fn pi_mode() {
    let mut d: u32 = 3;
    let wall = 80.0_f32;
    let w1 = 40.0_f64;
    let mut x1 = 0.0_f64;
    let mut v1 = 0.0_f64;
    let mut x2 = 0.0_f64;
    let mut v2 = 0.0_f64;
    let mut m2 = 1.0_f64;
    let mut w2 = 60.0_f64;
    let mut count: u64 = 0;
    let mut reset = true;

    // wait one frame so the key press that opened this mode is not reused
    next_frame().await;

    loop {
        if is_key_pressed(KeyCode::Escape) {
            next_frame().await;
            return;
        }
        if is_key_pressed(KeyCode::Up) { d = (d + 1).min(6); reset = true; }
        if is_key_pressed(KeyCode::Down) { d = d.max(2) - 1; reset = true; }
        if is_key_pressed(KeyCode::Space) { reset = true; }
        if reset {
            reset = false;
            m2 = 100f64.powi(d as i32 - 1);
            w2 = 40.0 + 12.0 * d as f64;
            x1 = 120.0; v1 = 0.0;
            x2 = 400.0; v2 = -120.0;
            count = 0;
        }

        // exact event-driven simulation
        let mut remaining = get_frame_time().min(0.05) as f64;
        let mut events = 0;
        while events < 300000 {
            let t_wall = if v1 < 0.0 { (-x1 / v1).max(0.0) } else { f64::MAX };
            let closing = v1 - v2;
            let gap = x2 - (x1 + w1);
            let t_blk = if closing > 0.0 { (gap / closing).max(0.0) } else { f64::MAX };
            let t = t_wall.min(t_blk);
            if t > remaining {
                x1 += v1 * remaining;
                x2 += v2 * remaining;
                break;
            }
            x1 += v1 * t;
            x2 += v2 * t;
            remaining -= t;
            if t_wall <= t_blk {
                v1 = -v1;
                x1 = x1.max(0.0);
            } else {
                let n1 = ((1.0 - m2) * v1 + 2.0 * m2 * v2) / (1.0 + m2);
                let n2 = ((m2 - 1.0) * v2 + 2.0 * v1) / (1.0 + m2);
                v1 = n1;
                v2 = n2;
            }
            count += 1;
            events += 1;
        }
        let done = v1 >= 0.0 && v2 >= v1;

        clear_background(Color::from_rgba(18, 20, 28, 255));
        let gy = screen_height() * 0.7;
        draw_line(0.0, gy, screen_width(), gy, 3.0, GRAY);
        draw_rectangle(wall - 20.0, gy - 220.0, 20.0, 220.0, LIGHTGRAY);
        draw_rectangle(wall + x1 as f32, gy - w1 as f32, w1 as f32, w1 as f32, SKYBLUE);
        draw_rectangle(wall + x2 as f32, gy - w2 as f32, w2 as f32, w2 as f32, ORANGE);
        draw_text("1 kg", wall + x1 as f32, gy + 22.0, 20.0, WHITE);
        draw_text(&format!("{} kg", m2 as u64), wall + x2 as f32, gy + 22.0, 20.0, WHITE);

        let s = count.to_string();
        let pi_txt = if s.len() > 1 { format!("{}.{}", &s[..1], &s[1..]) } else { s.clone() };
        draw_text("PI BILLIARDS", 20.0, 40.0, 36.0, WHITE);
        draw_text(&format!("Collisions: {}", count), 20.0, 90.0, 48.0, YELLOW);
        draw_text(&format!("Read as digits: {}", pi_txt), 20.0, 135.0, 32.0, GREEN);
        draw_text(&format!("Big mass = 100^{} = {}   digits: {}", d - 1, m2 as u64, d), 20.0, 175.0, 24.0, WHITE);
        if done { draw_text("Done! No more collisions.", 20.0, 210.0, 28.0, ORANGE); }
        draw_text("Up/Down: digits | Space: restart | Esc: back", 20.0, screen_height() - 20.0, 22.0, GRAY);
        next_frame().await;
    }
}
