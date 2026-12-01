//! Kichik stereo reverb ("xona"), Freeverb uslubida: 4 ta comb + 2 ta allpass
//! har kanalga. Barcha xotira `new()` da ajratiladi — audio oqimida emas.

struct Comb {
    buf: Vec<f32>,
    pos: usize,
    store: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Comb { buf: vec![0.0; len.max(1)], pos: 0, store: 0.0 }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let out = self.buf[self.pos];
        self.store = out * (1.0 - damp) + self.store * damp;
        self.buf[self.pos] = input + self.store * feedback;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

struct Allpass {
    buf: Vec<f32>,
    pos: usize,
}

impl Allpass {
    fn new(len: usize) -> Self {
        Allpass { buf: vec![0.0; len.max(1)], pos: 0 }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let b = self.buf[self.pos];
        let out = b - input;
        self.buf[self.pos] = input + b * 0.5;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

struct Channel {
    combs: Vec<Comb>,
    allpasses: Vec<Allpass>,
}

impl Channel {
    fn new(sr: f32, spread: usize) -> Self {
        let scale = sr / 44_100.0;
        let len = |n: usize| ((n + spread) as f32 * scale) as usize;
        Channel {
            combs: [1116, 1277, 1422, 1557].iter().map(|&n| Comb::new(len(n))).collect(),
            allpasses: [556, 441].iter().map(|&n| Allpass::new(len(n))).collect(),
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let mut out = 0.0;
        for c in &mut self.combs {
            out += c.process(input, feedback, damp);
        }
        for a in &mut self.allpasses {
            out = a.process(out);
        }
        out
    }
}

pub struct Reverb {
    left: Channel,
    right: Channel,
    feedback: f32,
    damp: f32,
}

impl Reverb {
    pub fn new(sr: f32) -> Self {
        Reverb {
            left: Channel::new(sr, 0),
            right: Channel::new(sr, 23),
            feedback: 0.8,
            damp: 0.35,
        }
    }

    /// Faqat "nam" (reverb) signalni qaytaradi.
    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let input = (l + r) * 0.04;
        (
            self.left.process(input, self.feedback, self.damp),
            self.right.process(input, self.feedback, self.damp),
        )
    }
}
