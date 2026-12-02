use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;

use core::hint::unreachable_unchecked;

use simply_simd::{Arch, Simd, enable_targets};

use crate::api::grid::interface::GridNoiseParams;
use crate::noise::combiners::{Combiner, CombinerState};
use crate::noise::generators::perlin::batch_2d::{X_GRADIENTS_2D, Y_GRADIENTS_2D};
use crate::noise::util::constants::{BYTE_SHUFFLE, HASH_PRIME};
use crate::noise::util::grid_data::{Lerp, PVGridInfo};
use crate::noise::util::grid_helpers::{
    Arena, ArenaBuffer, InterpolationConfig, MaybeUninitSliceSimdExt, pad_grid_size,
    validate_grid_size, validate_state_size, *,
};
use crate::{GridGenerator, Octave, Perlin};

pub struct PerlinGradients2D<'a> {
    pub top: [&'a mut [MaybeUninit<f32>]; 2],
    pub bot: [&'a mut [MaybeUninit<f32>]; 2],
}

impl<'a> PerlinGradients2D<'a> {
    #[inline(always)]
    pub fn new(arena: &'a mut Arena, size: usize) -> Self {
        Self {
            top: [arena.allocate(size), arena.allocate(size)],
            bot: [arena.allocate(size), arena.allocate(size)],
        }
    }

    #[inline(always)]
    pub fn swap_top_bottom(&mut self) {
        std::mem::swap(&mut self.top, &mut self.bot);
    }
}

const MAX_FUSIONS: usize = 8;

struct PerlinBuffer2D<'a, 'b, A: Arch> {
    pub params: &'a GridNoiseParams<'a, 2>,
    pub data: &'a mut RawBuffer<'b, A>,
    pub seeds: &'a [u32],
    pub octaves: &'a [Octave<2>],
    pub padded_size: [usize; 2],
    pub total_size: usize,
    pub initialize: bool,
    pub finalize: bool,
    pub infos: [PVGridInfo<2>; MAX_FUSIONS],
    pub cell_indices: [[usize; 2]; MAX_FUSIONS],
    pub distances: [[usize; 2]; MAX_FUSIONS],
    pub fade_factors: [[usize; 2]; MAX_FUSIONS],
    pub top_grads: [[usize; 2]; MAX_FUSIONS],
    pub bot_grads: [[usize; 2]; MAX_FUSIONS],
    pub thresholds: [usize; MAX_FUSIONS],
    pub lane_cache: [usize; MAX_FUSIONS],
    pub cache_valid: [bool; MAX_FUSIONS],
}

const LERP: u8 = Lerp::Quintic as u8;
impl<'a, 'b, A: Arch> PerlinBuffer2D<'a, 'b, A> {
    pub fn new(
        buf: &'a mut RawBuffer<'b, A>,
        params: &'a GridNoiseParams<'b, 2>,
        padded_size: [usize; 2],
        octaves_range: Range<usize>,
        intialize: bool,
        finalize: bool,
    ) -> Self {
        let mut buf = Self {
            params,
            data: buf,
            seeds: &params.seeds[octaves_range.clone()],
            octaves: &params.octaves[octaves_range.clone()],
            total_size: params.grid_size.iter().product(),
            initialize: intialize,
            finalize,
            padded_size,
            infos: std::array::from_fn(|_| PVGridInfo::new()),
            cell_indices: Default::default(),
            distances: Default::default(),
            fade_factors: Default::default(),
            top_grads: Default::default(),
            bot_grads: Default::default(),
            thresholds: Default::default(),
            lane_cache: Default::default(),
            cache_valid: Default::default(),
        };

        buf.mark_indices();
        buf.fill_grid_data(octaves_range.start);

        buf
    }

    fn mark_indices(&mut self) {
        let px = self.padded_size[0];
        let py = self.padded_size[1];
        let step = px + py;
        for i in 0..self.octaves.len() {
            let offset = i * 3 * step;
            self.cell_indices[i] = [offset, offset + px];
            self.distances[i] = [offset + step, offset + step + px];
            self.fade_factors[i] = [offset + 2 * step, offset + 2 * step + px];
        }

        let start = 3 * step * self.octaves.len();
        for i in 0..self.octaves.len() {
            let offset = start + i * 4 * self.padded_size[0];
            self.top_grads[i] = [offset, offset + px];
            self.bot_grads[i] = [offset + 2 * px, offset + 3 * px];
        }

        let cache_start = start + 4 * px * self.octaves.len();
        for i in 0..self.octaves.len() {
            self.lane_cache[i] = cache_start + i * 4 * px;
        }
    }

    fn fill_grid_data(&mut self, octaves_start: usize) {
        let step = self.padded_size[0] + self.padded_size[1];
        for i in 0..self.octaves.len() {
            let start = self.cell_indices[i][0];
            let slice = unsafe { self.data.get_slice_mut(start..start + 3 * step) };
            self.infos[i].fill::<A, LERP>(self.params, slice, &self.padded_size, i + octaves_start);
        }
    }

    pub fn fill_top_gradients(&mut self, octave: usize, y_it: u32) {
        let info = &self.infos[octave];
        let grads = self.top_grads[octave];
        let x_dist = self.distances[octave][0];
        let x_fade = self.fade_factors[octave][0];
        let x_thresholds = self.cell_indices[octave][0];
        let indices = (x_dist, x_fade, x_thresholds);
        let seed = self.seeds[octave];
        let freq = self.octaves[octave].frequency;

        GradientFiller::<A>::fill_gradients(
            info,
            self.params,
            self.data,
            grads,
            indices,
            y_it,
            seed,
            freq,
        );
    }

    pub fn init_gradients(&mut self) {
        for i in 0..self.octaves.len() {
            self.fill_top_gradients(i, 0);
            self.fill_bot_gradients(i, 0);
        }
    }

    pub fn fill_bot_gradients(&mut self, octave: usize, y_it: u32) {
        let info = &self.infos[octave];
        let grads = self.bot_grads[octave];
        let x_dist = self.distances[octave][0];
        let x_fade = self.fade_factors[octave][0];
        let x_thresholds = self.cell_indices[octave][0];
        let indices = (x_dist, x_fade, x_thresholds);
        let seed = self.seeds[octave];
        let freq = self.octaves[octave].frequency;

        GradientFiller::<A>::fill_gradients(
            info,
            self.params,
            self.data,
            grads,
            indices,
            y_it + 1,
            seed,
            freq,
        );
    }

    pub fn swap_gradients(&mut self, octave: usize) {
        std::mem::swap(&mut self.top_grads[octave], &mut self.bot_grads[octave]);
    }

    pub fn update_gradients(&mut self, y_it: u32) -> usize {
        let mut next_threshold = u32::MAX;
        for i in 0..self.octaves.len() {
            let idx = self.cell_indices[i][1] + self.thresholds[i];
            let val = unsafe { self.data.load::<u32>(idx) };
            next_threshold = next_threshold.min(val);

            if val == y_it {
                self.swap_gradients(i);
                self.fill_bot_gradients(i, y_it);
                self.thresholds[i] += 1;
                self.cache_valid[i] = false;
            }
        }
        next_threshold as usize
    }

    pub fn interpolate<C: Combiner>(
        &mut self,
        config: &C::Config,
        y_range: Range<usize>,
        state: &mut [f32],
        dst: &mut [f32],
    ) {
        DottedBilerpExecuter::<A, C>::fill_interpolations(
            self.params,
            config,
            y_range,
            self,
            state,
            dst,
        );
    }
}

#[enable_targets(A)]
impl GridGenerator<2> for Perlin {
    type GenConfig = ();
    #[inline(never)]
    fn sample_grid<A: Arch, C: Combiner>(
        params: GridNoiseParams<2>,
        fractal_config: C::Config,
        _gen_cfg: (),
        state: &mut [f32],
        dst: &mut [f32],
    ) {
        // Validate the inputs.
        validate_grid_size(params.grid_size, dst.len());
        validate_state_size::<C, A, _>(params.grid_size, state.len());
        let padded_size = pad_grid_size::<A, _>(params.grid_size);

        let num_octaves = params.octaves.len();
        // The interpolator no longer checks this: it must hold here.
        let max_octaves = (A::NUM_SIMD_REG / 8).max(1);
        let max_fusion = num_octaves.min(max_octaves);

        // 3 * padded_size[1] + 3 * padded_size[0] for grid data,
        // 4 * padded_size[0] for the two x-lerped gradient rows (x and y each),
        // 4 * padded_size[0] for the lane cache.
        let octave_cache = padded_size[1] * 3 + padded_size[0] * 11;
        let required_cache = max_fusion * octave_cache;

        let mut cache = ArenaBuffer::<A>::with_capacity(required_cache);
        let mut buf = RawBuffer::with_cache(&mut cache);

        // Iterate over a variable number of octaves at the same time to fuse
        // computation across octaves.
        for i in (0..num_octaves).step_by(max_octaves) {
            let init = params.initialize && (i == 0);
            let finit = params.finalize && (i + max_octaves) < num_octaves;

            // Give index labels to the raw buffer.
            let range = i..(i + max_octaves).min(num_octaves);
            let mut buf = PerlinBuffer2D::new(&mut buf, &params, padded_size, range, init, finit);

            // Initialize gradients.
            buf.init_gradients();

            let mut cur_y = 0;
            while cur_y < params.grid_size[1] {
                // Update any gradients that need updating.
                let next_y = buf.update_gradients(cur_y as u32);

                buf.interpolate::<C>(&fractal_config, cur_y..next_y, state, dst);

                cur_y = next_y;
            }
        }
    }
}

pub(super) struct GradientFiller<'a, A: Arch> {
    seed: u32,
    grid_info: &'a PVGridInfo<2>,
    grad_indices: [usize; 2],
    dist_index: usize,
    fade_index: usize,
    thresholds_index: usize,
    y_freq: f32,
    y_tiling: Option<u32>,
    prime: Simd<u32, A>,
    shuffle_indices: Simd<u8, A>,
    x_cur: Simd<i32, A>,
    y_shuf: Simd<u32, A>,
    x_stride: Simd<u32, A>,
    x_tiling: Simd<f32, A>,
    seed_vec: Simd<u32, A>,
    has_tiling: bool,
    x_prev_grad: Simd<f32, A>,
    y_prev_grad: Simd<f32, A>,
    x_cur_index: u32,
    end_index: u32,
    cur_loop: u32,
}

impl<'a, A: Arch> GradientFiller<'a, A> {
    #[inline(never)]
    pub(crate) fn fill_gradients(
        grid_info: &'a PVGridInfo<2>,
        params: &'a GridNoiseParams<'a, 2>,
        out: &mut RawBuffer<A>,
        grad_indices: [usize; 2],
        info_indices: (usize, usize, usize),
        y_it: u32,
        seed: u32,
        frequency: [f32; 2],
    ) {
        let x_tiling = params.tiling[0].unwrap_or(0) as f32;
        let x_tiling = Simd::splat(x_tiling * frequency[0]);
        let has_tiling = params.tiling[0].is_some();
        let mut filler = Self {
            seed,
            grid_info,
            grad_indices,
            dist_index: info_indices.0,
            fade_index: info_indices.1,
            thresholds_index: info_indices.2,
            prime: Simd::splat(HASH_PRIME),
            shuffle_indices: unsafe { Simd::<u8, A>::from_slice_unchecked(&BYTE_SHUFFLE[..]) },
            x_cur: Simd::zero(),
            y_freq: frequency[1],
            y_tiling: params.tiling[1],
            y_shuf: Simd::zero(),
            x_stride: Simd::zero(),
            seed_vec: Simd::splat(seed),
            x_tiling,
            has_tiling,
            x_prev_grad: Simd::zero(),
            y_prev_grad: Simd::zero(),
            x_cur_index: 0,
            end_index: 0,
            cur_loop: 0,
        };

        let lanes = Simd::<f32, A>::LANES as u32;

        filler.end_index = filler.grid_info.num_loops[0] as u32 + 1;
        filler.x_cur_index = 0;
        filler.cur_loop = 0;
        filler.y_shuf = filler.compute_y_shuf(y_it);

        if !filler.has_tiling {
            // Normal path, set up strides with seed baked in.
            let iota_seed = Simd::iota(0) * Simd::<i32, A>::splat(filler.seed as i32);
            let start_seed = (filler.grid_info.grid_start[0] as u32).wrapping_mul(filler.seed);

            filler.x_cur = Simd::<i32, A>::splat(start_seed as i32) + iota_seed;
            filler.x_stride = Simd::<u32, A>::splat(lanes.wrapping_mul(filler.seed));
        } else {
            // Tiling path, unbaked strides.
            filler.x_cur = Simd::splat(filler.grid_info.grid_start[0]) + Simd::iota(0);
            filler.x_stride = Simd::splat(lanes);
        }

        // One runtime loop over groups of `lanes` grid points. The first group
        // seeds the previous gradient; the last may be partial. Both cases are
        // handled inside `fill_group` by value, not by separate code copies.
        let groups = filler.end_index.div_ceil(lanes);
        for group in 0..groups {
            filler.fill_group(group == 0, out);
        }
    }

    /// Fills the spans between consecutive grid points for one group of lanes.
    /// Out of line on purpose: exactly one copy of the interpolation loop no
    /// matter how many (first / last / tiling) combinations exist.
    #[inline(always)]
    fn fill_group(&mut self, first: bool, out: &mut RawBuffer<A>) {
        let lanes = Simd::<f32, A>::LANES as u32;
        let one = Simd::splat(1);

        let (x_grads, y_grads) = self.compute_grads();

        // Spans left overall, capped by what this group's lanes can cover.
        // First group: lane 0 only seeds `prev`, so it covers `lanes - 1`.
        let remaining = (self.end_index - 1).saturating_sub(self.cur_loop);
        let num_set_loops = remaining.min(lanes - first as u32);

        let mut cur_permute = Simd::<u32, A>::zero();
        if first {
            self.x_prev_grad = x_grads.permute_32(cur_permute);
            self.y_prev_grad = y_grads.permute_32(cur_permute);
            cur_permute += one;
        }

        let mut x_prev = self.x_prev_grad;
        let mut y_prev = self.y_prev_grad;
        let mut x_cur_index = self.x_cur_index;
        let mut cur_loop = self.cur_loop;

        for _ in 0..num_set_loops {
            let x_next_index = unsafe { out.load(self.thresholds_index + cur_loop as usize) };

            let x_next_grad = x_grads.permute_32(cur_permute);
            let y_next_grad = y_grads.permute_32(cur_permute);

            let y_dif = y_next_grad - y_prev;
            let x_dif = x_next_grad - x_prev;

            let end = x_next_index as usize;
            let mut index = x_cur_index as usize;
            while index < end {
                let dist = unsafe { out.load_simd(self.dist_index + index) };
                let x_fade = unsafe { out.load_simd(self.fade_index + index) };

                // Get the dot products.
                let left_dot = x_prev * dist;
                let x_dotted_dif = x_dif.mul_sub(dist, x_next_grad); // Equal to x(d - 1).

                // Interpolate with the x-fade factory.
                let x_component = x_fade.mul_add(x_dotted_dif, left_dot);
                let y_component = x_fade.mul_add(y_dif, y_prev);

                unsafe {
                    out.store_simd(self.grad_indices[0] + index, x_component);
                    out.store_simd(self.grad_indices[1] + index, y_component);
                }

                index += Simd::<f32, A>::LANES;
            }

            cur_permute += one;
            x_prev = x_next_grad;
            y_prev = y_next_grad;
            x_cur_index = x_next_index;
            cur_loop += 1;
        }

        self.x_prev_grad = x_prev;
        self.y_prev_grad = y_prev;
        self.x_cur_index = x_cur_index;
        self.cur_loop = cur_loop;
        self.x_cur += self.x_stride.raw_cast();
    }

    #[inline(always)]
    fn compute_y_shuf(&self, y_it: u32) -> Simd<u32, A> {
        let y_start = self.grid_info.grid_start[1] + y_it as i32;
        let y_rem = self.y_tiling.map_or(y_start, |t| {
            let t = (t as f32 * self.y_freq) as i32;
            // Assert t > 0 to avoid checks after validation.
            unsafe { core::hint::assert_unchecked(t > 0) };
            y_start.rem_euclid(t)
        });
        let y_vec = Simd::<u32, A>::splat((y_rem as u32).wrapping_mul(self.seed));

        let prime = Simd::<u32, A>::splat(HASH_PRIME);
        let shuffle_indices = unsafe { Simd::<u8, A>::from_slice_unchecked(&BYTE_SHUFFLE[..]) };
        y_vec.permute_8(shuffle_indices) ^ prime
    }

    #[inline(always)]
    fn compute_grads(&self) -> (Simd<f32, A>, Simd<f32, A>) {
        // If tiling, wrap the coordinates before seeding.
        // Otherwise just take the current x_cur as it has strides
        // with the seed baked in. Runtime branch, once per group of lanes.
        let x_cur = if self.has_tiling {
            let x_floats = self.x_cur.cast_float();
            let x_rem = x_floats - (x_floats / self.x_tiling).floor() * self.x_tiling;
            x_rem.cast_int_round().raw_cast() * self.seed_vec
        } else {
            self.x_cur.raw_cast()
        };

        let x_shuf = x_cur.permute_8(self.shuffle_indices).raw_cast() ^ self.prime;
        let indices: Simd<u32, A> = (self.y_shuf * x_shuf) >> 29;

        let x_grads = indices.gather(&X_GRADIENTS_2D);
        let y_grads = indices.gather(&Y_GRADIENTS_2D);

        (x_grads, y_grads)
    }
}

/// Runs `body` for block indices `n - 1, n - 2, ..., 0` by jumping into the
/// middle of a fully unrolled sequence (Duff's device). A macro (not a closure)
/// so the body is pasted inline and nothing takes the address of the lane
/// state. `$max` must be a compile-time constant after inlining. When `$n` is
/// also a constant (the specialized head path) the jump folds away and this is
/// straight-line code with constant lane indices.
macro_rules! duff_blocks {
    ($max:expr, $n:expr, |$bi:ident| $body:block) => {{
        let max: usize = $max;
        let n: usize = $n;
        debug_assert!(max <= 8);
        debug_assert!(n <= max);
        let n = n.min(max);

        macro_rules! body {
            ($v:literal) => {
                if $v < max {
                    let $bi: usize = $v;
                    $body
                }
            };
        }

        'done: {
            'l1: {
                'l2: {
                    'l3: {
                        'l4: {
                            'l5: {
                                'l6: {
                                    'l7: {
                                        'l8: {
                                            match n {
                                                8 => break 'l8,
                                                7 => break 'l7,
                                                6 => break 'l6,
                                                5 => break 'l5,
                                                4 => break 'l4,
                                                3 => break 'l3,
                                                2 => break 'l2,
                                                1 => break 'l1,
                                                _ => break 'done,
                                            }
                                        }
                                        body!(7);
                                    }
                                    body!(6);
                                }
                                body!(5);
                            }
                            body!(4);
                        }
                        body!(3);
                    }
                    body!(2);
                }
                body!(1);
            }
            body!(0);
        }
    }};
}

// ---------------------------------------------------------------------------
// Interpolator
//
// Shape of the code
// -----------------
//   fill_interpolations   thin dispatcher on octave count
//   go::<FUSION>          builds a read-only `Ctx` from the buffer ONCE
//   run::<FUSION, INIT, FINAL>
//                         the hot path. `INIT`/`FINAL` are const generics, so
//                         the combiner-state branches are gone from the head.
//                         Out of line, so every argument is noalias.
//   tail::<FUSION, MODE>  cold path, out of line. MODE (FULL / PARTIAL /
//                         SCALAR) is const; INIT/FINAL are runtime here, and
//                         the number of whole tail blocks is a Duff count, so
//                         one copy serves every tail size.
//
// There is no `self` anywhere in the hot loops. Everything they read is in
// `Ctx` (immutable, behind a noalias `&`) or is a `&mut` argument (state, dst,
// the buffer), so no store can force a reload of a loop invariant, and the
// lane arrays are locals indexed by constants, which is what lets them stay
// in registers.
// ---------------------------------------------------------------------------

const LANE_SLOTS: usize = 8;

/// Per-block interpolation state.
#[derive(Clone, Copy)]
struct Lane<A: Arch> {
    top: Simd<f32, A>,
    dif: Simd<f32, A>,
    top_step: Simd<f32, A>,
    dif_step: Simd<f32, A>,
}

impl<A: Arch> Lane<A> {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            top: Simd::zero(),
            dif: Simd::zero(),
            top_step: Simd::zero(),
            dif_step: Simd::zero(),
        }
    }
}

/// Lanes live in a *local* array. Every index into it is a compile-time
/// constant after inlining, so LLVM can split it into SSA values (registers).
type Lanes<A> = [Lane<A>; LANE_SLOTS];

#[derive(Default, Clone, Copy)]
pub struct GradMetadata {
    pub x_top: usize,
    pub x_bot: usize,
    pub y_top: usize,
    pub y_bot: usize,
    /// Start of this block's cached lane state (before adding the x offset).
    pub cache: usize,
    pub weight: f32,
    pub y_lo_increment: f32,
    pub y_hi_increment: f32,
    pub y_weighted_increment: f32,
}

/// Per-call scalars the row loop reads, hoisted out of the buffer.
#[derive(Clone, Copy)]
struct Hot {
    total_size: usize,
    plane_stride: usize,
    width: usize,
    weights: [f32; LANE_SLOTS],
    /// Per octave: base of the y fade-factor table (one scalar load per row).
    y_lerp: [*const f32; LANE_SLOTS],
}

/// Everything the hot loops need, built once per `fill_interpolations` call.
struct Ctx<'r, A: Arch, C: Combiner> {
    hot: Hot,
    meta: [GradMetadata; LANE_SLOTS],
    valid: [bool; LANE_SLOTS],
    config: &'r InterpolationConfig<A>,
    combiner_config: &'r C::Config,
    y_start: usize,
    y_end: usize,
}

/// Namespace for the interpolator (it holds no state).
#[allow(dead_code)]
pub(crate) struct DottedBilerpExecuter<A: Arch, C: Combiner>(PhantomData<(A, C)>);

impl<A: Arch, C: Combiner> DottedBilerpExecuter<A, C> {
    const MAX_BLOCKS: usize = A::NUM_SIMD_REG / 8;
    const LANES: usize = Simd::<f32, A>::LANES;

    /// Full SIMD blocks per octave per x-chunk. Never zero (a zero here made
    /// `x += 0` loop forever). Constant per FUSION: no runtime division.
    #[inline(always)]
    const fn bpo<const FUSION: usize>() -> usize {
        let n = Self::MAX_BLOCKS / FUSION;
        if n == 0 { 1 } else { n }
    }

    /// Thin dispatcher: one instance per octave count.
    ///
    /// Contract (guaranteed by `sample_grid`, not checked here):
    ///   1 <= octaves <= A::NUM_SIMD_REG / 8
    #[inline(never)]
    pub fn fill_interpolations(
        params: &GridNoiseParams<2>,
        combiner_config: &C::Config,
        y_range: Range<usize>,
        grads: &mut PerlinBuffer2D<A>,
        state: &mut [f32],
        dst: &mut [f32],
    ) {
        // update_gradients can return y_it itself.
        if y_range.is_empty() {
            return;
        }
        let (y_start, y_end) = (y_range.start, y_range.end);

        let n = grads.octaves.len();
        debug_assert!((1..=Self::MAX_BLOCKS.min(LANE_SLOTS)).contains(&n));

        macro_rules! go {
            ($n:literal) => {
                Self::go::<$n>(params, combiner_config, y_start, y_end, grads, state, dst)
            };
        }

        match n {
            1 => go!(1),
            2 => go!(2),
            3 => go!(3),
            4 => go!(4),
            5 => go!(5),
            6 => go!(6),
            7 => go!(7),
            8 => go!(8),
            _ => unsafe { unreachable_unchecked() },
        }
    }

    #[inline(never)]
    fn go<const FUSION: usize>(
        params: &GridNoiseParams<2>,
        combiner_config: &C::Config,
        y_start: usize,
        y_end: usize,
        grads: &mut PerlinBuffer2D<A>,
        state: &mut [f32],
        dst: &mut [f32],
    ) {
        // Constant: instances the target can't hold in registers vanish.
        if FUSION > Self::MAX_BLOCKS || FUSION > LANE_SLOTS {
            unsafe { unreachable_unchecked() }
        }

        let bpo = Self::bpo::<FUSION>();
        let width = params.grid_size[0];

        // The config must describe the same chunk width the loops use, so the
        // tail is always narrower than `bpo` blocks.
        let config = InterpolationConfig::<A>::new(bpo, width);

        let initialize = grads.initialize;
        let finalize = grads.finalize;

        let mut hot = Hot {
            total_size: grads.total_size,
            plane_stride: grads.padded_size[0],
            width,
            weights: [0.0; LANE_SLOTS],
            y_lerp: [core::ptr::null(); LANE_SLOTS],
        };
        let mut meta: [GradMetadata; LANE_SLOTS] = Default::default();

        // Everything below reads `grads` fields other than `data`, which is
        // reborrowed here for the rest of the call.
        let valid = grads.cache_valid;
        let data = &mut *grads.data;
        let base = data.slice.as_mut_ptr() as *mut f32;

        for octave in 0..FUSION {
            unsafe {
                let y_frac_idx = grads.distances.get_unchecked(octave)[1] + y_start;
                let y_frac_start = *base.add(y_frac_idx);
                let weight = grads.octaves.get_unchecked(octave).weight;
                let weighted_increment =
                    weight * grads.infos.get_unchecked(octave).increment[1];
                let cache_base = *grads.lane_cache.get_unchecked(octave);
                let top = *grads.top_grads.get_unchecked(octave);
                let bot = *grads.bot_grads.get_unchecked(octave);

                *hot.weights.get_unchecked_mut(octave) = weight;
                *hot.y_lerp.get_unchecked_mut(octave) =
                    base.add(grads.fade_factors.get_unchecked(octave)[1]) as *const f32;

                for k in 0..bpo {
                    let offset = k * Self::LANES;
                    let m = meta.get_unchecked_mut(octave + k * FUSION);
                    m.x_top = top[0] + offset;
                    m.y_top = top[1] + offset;
                    m.x_bot = bot[0] + offset;
                    m.y_bot = bot[1] + offset;
                    m.cache = cache_base + offset;
                    m.weight = weight;
                    m.y_lo_increment = y_frac_start - 1.0;
                    m.y_hi_increment = y_frac_start;
                    m.y_weighted_increment = weighted_increment;
                }
            }
        }

        let cx = Ctx::<A, C> {
            hot,
            meta,
            valid,
            config: &config,
            combiner_config,
            y_start,
            y_end,
        };

        macro_rules! run {
            ($init:literal, $fin:literal) => {
                Self::run::<FUSION, $init, $fin>(&cx, data, state, dst)
            };
        }

        // INIT / FINAL pick one of four fully specialized hot paths.
        match (initialize, finalize) {
            (true, true) => run!(true, true),
            (true, false) => run!(true, false),
            (false, true) => run!(false, true),
            (false, false) => run!(false, false),
        }

        // Lane state now sits at `y_end` for every octave. Only kept with >1
        // octave: with one octave every range break is that octave's own
        // gradient swap, which invalidates the cache anyway.
        if FUSION > 1 {
            for i in 0..FUSION {
                unsafe { *grads.cache_valid.get_unchecked_mut(i) = true };
            }
        }
    }

    /// The hot path: all full x-chunks, then a call into the cold tail.
    /// Out of line on purpose: every argument arrives noalias, so LLVM keeps
    /// loop invariants in registers across the stores to `dst` and `state`.
    #[inline(never)]
    fn run<const FUSION: usize, const INIT: bool, const FINAL: bool>(
        cx: &Ctx<A, C>,
        data: &mut RawBuffer<A>,
        state: &mut [f32],
        dst: &mut [f32],
    ) {
        let bpo = Self::bpo::<FUSION>();
        let tail_start = cx.config.block_tail_start;
        let block_lanes = cx.config.block_lanes;

        let mut x = 0;
        while x < tail_start {
            Self::chunk::<FUSION, false, FULL>(cx, data, state, dst, x, bpo, INIT, FINAL);
            x += block_lanes;
        }

        if cx.config.has_block_tail {
            std::hint::cold_path();
            let size = cx.config.block_tail_size;

            // Same mapping as the original: no partial block -> whole vectors
            // only; a partial block with no head and no whole vectors is the
            // scalar case; every other partial block is a (overlapping) one.
            match (cx.config.has_partial, cx.config.has_block_head) {
                (false, _) => {
                    if size > 0 {
                        Self::tail::<FUSION, FULL>(cx, data, state, dst, size, INIT, FINAL);
                    }
                }
                (true, false) if size == 0 => {
                    Self::tail::<FUSION, SCALAR>(cx, data, state, dst, size, INIT, FINAL);
                }
                (true, _) => {
                    Self::tail::<FUSION, PARTIAL>(cx, data, state, dst, size, INIT, FINAL);
                }
            }
        }
    }

    /// Cold path: one out-of-line copy per (FUSION, MODE). `n_full` is a
    /// runtime Duff count, so every tail size shares this code.
    #[inline(never)]
    fn tail<const FUSION: usize, const MODE: u8>(
        cx: &Ctx<A, C>,
        data: &mut RawBuffer<A>,
        state: &mut [f32],
        dst: &mut [f32],
        n_full: usize,
        init: bool,
        fin: bool,
    ) {
        let x = cx.config.block_tail_start;
        Self::chunk::<FUSION, true, MODE>(cx, data, state, dst, x, n_full, init, fin);
    }

    /// One x-chunk across the whole y range. Lanes are locals here.
    ///
    /// `n_full` is a constant (`bpo`) on the head path and a runtime count on
    /// the tail; `init`/`fin` are constants on the head and runtime on the
    /// tail. Everything below is `inline(always)`, so each caller gets its
    /// own folded copy.
    #[inline(always)]
    fn chunk<const FUSION: usize, const IS_TAIL: bool, const MODE: u8>(
        cx: &Ctx<A, C>,
        data: &mut RawBuffer<A>,
        state: &mut [f32],
        dst: &mut [f32],
        x: usize,
        n_full: usize,
        init: bool,
        fin: bool,
    ) {
        let mut lanes: Lanes<A> = [Lane::zero(); LANE_SLOTS];
        // Partial/scalar block: one lane per octave, indexed by octave.
        let mut tail: Lanes<A> = [Lane::zero(); LANE_SLOTS];

        Self::init_chunk::<FUSION, MODE>(cx, &*data, &mut lanes, &mut tail, x, n_full);
        Self::walk::<FUSION, IS_TAIL, MODE>(
            cx, &mut lanes, &mut tail, state, dst, x, n_full, init, fin,
        );
        Self::save_chunk::<FUSION, MODE>(cx, data, &lanes, &tail, x, n_full);
    }

    #[inline(always)]
    fn init_chunk<const FUSION: usize, const MODE: u8>(
        cx: &Ctx<A, C>,
        data: &RawBuffer<A>,
        lanes: &mut Lanes<A>,
        tail: &mut Lanes<A>,
        x: usize,
        n_full: usize,
    ) {
        // Slot s = octave + k * FUSION; s % FUSION is a constant in the body.
        duff_blocks!(Self::bpo::<FUSION>() * FUSION, n_full * FUSION, |s| {
            let lane = unsafe { lanes.get_unchecked_mut(s) };
            let metadata = unsafe { cx.meta.get_unchecked(s) };
            Self::init_lane::<FULL, FUSION>(cx, data, lane, metadata, s % FUSION, x, x);
        });

        // Partial/scalar block: gradients are addressed from the array base
        // (index 0) and the config supplies the position; the cache slot is
        // simply the next free vector after the whole blocks.
        if MODE != FULL {
            let cache_index = x + n_full * Self::LANES;
            duff_blocks!(FUSION, FUSION, |octave| {
                let lane = unsafe { tail.get_unchecked_mut(octave) };
                let metadata = unsafe { cx.meta.get_unchecked(octave) };
                Self::init_lane::<MODE, FUSION>(cx, data, lane, metadata, octave, 0, cache_index);
            });
        }
    }

    #[inline(always)]
    fn init_lane<const ACCESS_MODE: u8, const FUSION: usize>(
        cx: &Ctx<A, C>,
        data: &RawBuffer<A>,
        lane: &mut Lane<A>,
        metadata: &GradMetadata,
        octave: usize,
        grad_index: usize,
        cache_index: usize,
    ) {
        // Resume from where the previous call left off. Never used with a
        // single octave (`FUSION > 1` is a constant).
        if FUSION > 1 && unsafe { *cx.valid.get_unchecked(octave) } {
            let stride = cx.hot.plane_stride;
            let base = metadata.cache + cache_index;
            unsafe {
                lane.top = data.load_simd(base);
                lane.dif = data.load_simd(base + stride);
                lane.top_step = data.load_simd(base + 2 * stride);
                lane.dif_step = data.load_simd(base + 3 * stride);
            }
            return;
        }

        let slice = &data.slice;
        let (ax_t, ay_t, ax_b, ay_b) = unsafe {
            (
                slice.ld_buf::<ACCESS_MODE>(metadata.x_top + grad_index, cx.config),
                slice.ld_buf::<ACCESS_MODE>(metadata.y_top + grad_index, cx.config),
                slice.ld_buf::<ACCESS_MODE>(metadata.x_bot + grad_index, cx.config),
                slice.ld_buf::<ACCESS_MODE>(metadata.y_bot + grad_index, cx.config),
            )
        };

        // Dot product at the current y offset for the top and bottom grid rows.
        let y_hi_increment = Simd::splat(metadata.y_hi_increment);
        let y_lo_increment = Simd::splat(metadata.y_lo_increment);
        let mut top = ay_t.mul_add(y_hi_increment, ax_t);
        let mut bot = ay_b.mul_add(y_lo_increment, ax_b);

        if !C::MANUAL_WEIGHT_PROCESSING {
            let weight = Simd::splat(metadata.weight);
            top *= weight;
            bot *= weight;
        }

        let y_weighted_increment = Simd::splat(metadata.y_weighted_increment);

        lane.top = top;
        lane.dif = bot - top;
        lane.top_step = ay_t * y_weighted_increment;
        lane.dif_step = (ay_b - ay_t) * y_weighted_increment;
    }

    #[inline(always)]
    fn save_chunk<const FUSION: usize, const MODE: u8>(
        cx: &Ctx<A, C>,
        data: &mut RawBuffer<A>,
        lanes: &Lanes<A>,
        tail: &Lanes<A>,
        x: usize,
        n_full: usize,
    ) {
        if FUSION == 1 {
            return;
        }

        // Raw unaligned stores: `store_simd` carries an alignment assert that
        // compiles to a compare + panic branch per store. The arena is aligned
        // anyway, so these still become plain `vmovups`.
        let p = data.slice.as_mut_ptr() as *mut f32;
        let stride = cx.hot.plane_stride;
        let save = |base: usize, lane: &Lane<A>| unsafe {
            (p.add(base) as *mut Simd<f32, A>).write_unaligned(lane.top);
            (p.add(base + stride) as *mut Simd<f32, A>).write_unaligned(lane.dif);
            (p.add(base + 2 * stride) as *mut Simd<f32, A>).write_unaligned(lane.top_step);
            (p.add(base + 3 * stride) as *mut Simd<f32, A>).write_unaligned(lane.dif_step);
        };

        duff_blocks!(Self::bpo::<FUSION>() * FUSION, n_full * FUSION, |s| {
            let base = unsafe { cx.meta.get_unchecked(s).cache } + x;
            save(base, unsafe { lanes.get_unchecked(s) });
        });

        if MODE != FULL {
            let cache_index = x + n_full * Self::LANES;
            duff_blocks!(FUSION, FUSION, |octave| {
                let base = unsafe { cx.meta.get_unchecked(octave).cache } + cache_index;
                save(base, unsafe { tail.get_unchecked(octave) });
            });
        }
    }

    #[inline(always)]
    fn walk<const FUSION: usize, const IS_TAIL: bool, const MODE: u8>(
        cx: &Ctx<A, C>,
        lanes: &mut Lanes<A>,
        tail: &mut Lanes<A>,
        state: &mut [f32],
        dst: &mut [f32],
        x: usize,
        n_full: usize,
        init: bool,
        fin: bool,
    ) {
        let y_end = cx.y_end;
        let y_step = cx.hot.width;
        let mut y = cx.y_start;
        let mut row = y * y_step;
        let fast_end = y_end.saturating_sub(3);

        // Fast unrolled 4x y path, head chunks only. The tail stays a
        // single-row loop so its partial/scalar code isn't copied four times.
        if !IS_TAIL {
            while y < fast_end {
                Self::row::<FUSION, MODE>(cx, lanes, tail, state, dst, x, y, row, n_full, init, fin);
                Self::row::<FUSION, MODE>(
                    cx, lanes, tail, state, dst, x, y + 1, row + y_step, n_full, init, fin,
                );
                Self::row::<FUSION, MODE>(
                    cx, lanes, tail, state, dst, x, y + 2, row + 2 * y_step, n_full, init, fin,
                );
                Self::row::<FUSION, MODE>(
                    cx, lanes, tail, state, dst, x, y + 3, row + 3 * y_step, n_full, init, fin,
                );
                y += 4;
                row += y_step * 4;
            }
        }

        // Single-row path (the only one the tail uses).
        while y < y_end {
            Self::row::<FUSION, MODE>(cx, lanes, tail, state, dst, x, y, row, n_full, init, fin);
            y += 1;
            row += y_step;
        }
    }

    #[inline(always)]
    fn row<const FUSION: usize, const MODE: u8>(
        cx: &Ctx<A, C>,
        lanes: &mut Lanes<A>,
        tail: &mut Lanes<A>,
        state: &mut [f32],
        dst: &mut [f32],
        x: usize,
        y: usize,
        row: usize,
        n_full: usize,
        init: bool,
        fin: bool,
    ) {
        duff_blocks!(Self::bpo::<FUSION>(), n_full, |b| {
            let index = row + x + b * Self::LANES;
            Self::block::<FUSION, FULL>(cx, lanes, b * FUSION, index, y, state, dst, init, fin);
        });

        // Partial/scalar blocks address themselves from the row base.
        if MODE != FULL {
            Self::block::<FUSION, MODE>(cx, tail, 0, row, y, state, dst, init, fin);
        }
    }

    /// `base` is a constant after inlining (b * FUSION, or 0 for the tail).
    #[inline(always)]
    fn block<const FUSION: usize, const ACCESS_MODE: u8>(
        cx: &Ctx<A, C>,
        lanes: &mut Lanes<A>,
        base: usize,
        index: usize,
        y: usize,
        state_buf: &mut [f32],
        dst_buf: &mut [f32],
        init: bool,
        fin: bool,
    ) {
        let access_mode = SimdAccessMode::from_u8(ACCESS_MODE);
        let hot = &cx.hot;
        let config = cx.config;

        let y_lerp = Simd::splat(unsafe { *hot.y_lerp.get_unchecked(0).add(y) });
        let first_lane = unsafe { lanes.get_unchecked(base) };
        let sample = y_lerp.mul_add(first_lane.dif, first_lane.top);

        let weight = Simd::splat(unsafe { *hot.weights.get_unchecked(0) });

        // Initialize sample if it is the first and apply combiner algorithm
        // for subsequent samples.
        let (mut cur_state, mut result) = if init {
            C::initialize_sample(cx.combiner_config, weight, sample)
        } else {
            let mut cur_state = C::State::<A>::default();
            for i in 0..C::State::<A>::STATE_SIZE {
                let index = index + i * hot.total_size;
                cur_state[i] = unsafe { load_simd_rw(state_buf, index, config, access_mode) };
            }

            let cur_result = unsafe { load_simd_rw(dst_buf, index, config, access_mode) };
            C::apply_sample(cx.combiner_config, cur_state, weight, cur_result, sample)
        };

        for i in 1..FUSION {
            let weight = Simd::splat(unsafe { *hot.weights.get_unchecked(i) });
            let y_lerp = Simd::splat(unsafe { *hot.y_lerp.get_unchecked(i).add(y) });

            let lane = unsafe { lanes.get_unchecked(base + i) };
            let sample = y_lerp.mul_add(lane.dif, lane.top);
            (cur_state, result) =
                C::apply_sample(cx.combiner_config, cur_state, weight, result, sample);
        }

        // Save changes to state.
        if !fin {
            for i in 0..C::State::<A>::STATE_SIZE {
                let index = index + i * hot.total_size;
                unsafe { write_simd_rw(state_buf, index, cur_state[i], config, access_mode) };
            }
        }

        // Finalize result if it is the last one.
        if fin {
            result = C::finalize_sample(cx.combiner_config, cur_state, result);
        }

        // Save the result.
        unsafe { write_simd_rw(dst_buf, index, result, config, access_mode) };

        // Walk along the grid by accumulating interpolation components.
        for i in 0..FUSION {
            let lane = unsafe { lanes.get_unchecked_mut(base + i) };
            lane.dif += lane.dif_step;
            lane.top += lane.top_step;
        }
    }
}
