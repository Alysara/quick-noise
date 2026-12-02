use simply_simd::enable_targets;

use crate::api::alloc::SmartBuffer;
use crate::api::configs::*;
use crate::api::grid::interface::{GridGenerator, GridNoise, GridNoiseParams};
use crate::api::seed::gen_octave_seed;
use crate::math::random::Random;
use crate::noise::combiners::CombinerConfig;
use crate::noise::util::grid_helpers::{Arena, ArenaBuffer};
use crate::simd::Arch;
use crate::{Combiner, CombinerState, Octave};

#[enable_targets(A)]
impl<const D: usize, C: Combiner, G: GridGenerator<D>> GridNoise<D, C, G> {
    /// Samples a uniform grid of noise using config structs. Using the builders
    /// instead is recommended for ease-of-use.
    ///
    /// # Type Parameters:
    /// - `A`: The simd feature set to use.
    ///
    /// # Parameters:
    /// - `grid_config`: The parameters of the grid being sampled.
    /// - `noise_config`: The parameters of the noise being generated.
    /// - `combiner_config`: Additional parameters for the combiner algorithm.
    /// - `dst`: Slice to write the output noise results.
    pub fn sample<A: Arch>(
        grid_config: &GridConfig<D>,
        noise_config: &NoiseConfig<D>,
        combiner_config: &C::Config,
        gen_cfg: &G::GenConfig,
        dst: &mut [f32],
    ) {
        let num_octaves = noise_config.num_grid_octaves();

        // Fill with zeroes if there are no octaves.
        if num_octaves == 0 {
            if noise_config.initialize {
                dst.fill(0.0)
            }
            return;
        }

        let mut octave_buffer = SmartBuffer::<Octave<D>, 32>::new();
        let mut seed_buffer = SmartBuffer::<u32, 32>::new();

        let octaves = octave_buffer.get_slice_mut(num_octaves);
        let seeds = seed_buffer.get_slice_mut(num_octaves);

        let first_weight = match noise_config.normalization && C::WEIGHT_DECAY {
            true => noise_config.normalize_amplitude(noise_config.amplitude),
            false => noise_config.amplitude,
        };
        let first_freq = std::array::from_fn(|i| noise_config.scaling[i] * noise_config.frequency);
        let base_seed = Random::mix_u64_pair(grid_config.grid_seed, noise_config.seed);

        let mut cur_octave = Octave::<D>::new(first_freq, first_weight);
        for i in 0..num_octaves {
            octaves[i] = cur_octave;
            seeds[i] = gen_octave_seed(cur_octave.frequency, base_seed);

            for freq in cur_octave.frequency.iter_mut() {
                *freq *= noise_config.lacunarity;
            }
            cur_octave.weight *= noise_config.persistence;
        }

        let mut cur_config = *combiner_config;
        cur_config.populate_fields(num_octaves, noise_config.amplitude);

        let params = GridNoiseParams {
            seeds,
            grid_size: grid_config.grid_size,
            octaves,
            position: grid_config.position,
            magnification: noise_config.magnification,
            tiling: grid_config.tiling,
            initialize: noise_config.initialize,
            finalize: noise_config.finalize,
        };

        params.validate_tiling();

        let total_size: usize = grid_config.grid_size.iter().product();
        let needed_state_size = total_size * C::State::<A>::STATE_SIZE;
        let mut state_cache = ArenaBuffer::<A>::with_capacity(needed_state_size);
        let mut arena = Arena::with_cache(&mut state_cache);
        let state = arena.allocate(needed_state_size);
        let state = unsafe { state.assume_init_mut() };

        G::sample_grid::<A, C>(params, *combiner_config, *gen_cfg, state, dst);
    }
}
