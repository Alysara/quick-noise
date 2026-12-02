use std::marker::PhantomData;

use crate::Combiner;
use crate::api::configs::GridConfig;
use crate::api::grid::builder::GridNoiseBuilder;
use crate::api::grid::octaves_builder::OctaveGridNoiseBuilder;
use crate::api::octave::Octave;
use crate::math::random::Random;
use crate::simd::{Arch, StaticArch};

/// Handles raw parameters for grid noise generators
pub struct GridNoiseParams<'a, const D: usize> {
    pub grid_size: [usize; D],
    pub position: [f64; D],
    pub seeds: &'a [u32],
    pub octaves: &'a [Octave<D>],
    pub magnification: f32,
    pub tiling: [Option<u32>; D],
    pub initialize: bool,
    pub finalize: bool,
}

impl<'a, const D: usize> GridNoiseParams<'a, D> {
    pub fn validate_tiling(&self) {
        for octave in self.octaves {
            for i in 0..D {
                if let Some(val) = self.tiling[i] {
                    let float = val as f32 * octave.frequency[i];
                    let nearness = (float - float.round()).abs();
                    assert!(
                        nearness < 0.001,
                        "frequency does not align with the tiling of {val} (frequency={}, nearness={nearness})!",
                        octave.frequency[i]
                    );
                }
            }
        }
    }
}

pub trait GridGenerator<const D: usize>: Default + Copy + Clone + PartialEq {
    type GenConfig: Copy + Default;
    /// Generates noise for a grid region.
    ///
    /// # Type Parameters
    /// - `A`: Simd feature set
    /// - `C`: Type of combiner used to layer noise
    ///
    /// # Runtime Parameters
    /// - `params`: Config specifying general noise parameters
    /// - `combiner_config`: Config specifying combiner parameters
    /// - `state`: Buffer containing sample information across octaves
    /// - `dst`: Buffer to insert the results into
    fn sample_grid<A: Arch, C: Combiner>(
        params: GridNoiseParams<D>,
        combiner_config: C::Config,
        gen_cfg: Self::GenConfig,
        state: &mut [f32],
        dst: &mut [f32],
    );
}

/// Static struct for sampling grid noise.
pub struct GridNoise<const D: usize, C: Combiner, G: GridGenerator<D>> {
    _fractal: PhantomData<C>,
    _sampler: PhantomData<G>,
}

/// An interface struct for creating grid noise.
///
/// # Type Parameters
/// * `D: NoiseDimension` - Determines how many dimensions the grid has.
///
/// # Example
/// ```
/// use quick_noise::Grid;
///
/// // Subject to change.
/// let grid = Grid::<2>::new(32, 32)
///     .grid_position(0.0, 0.0)
///     .seed(1);
/// ```

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Grid<const D: usize, A: Arch = StaticArch> {
    pub(crate) config: GridConfig<D>,
    pub(crate) _arch: PhantomData<A>,
}

impl<const D: usize, A: Arch> Grid<D, A> {
    /// Determines the psuedo-random values used in noise generation called
    /// on this grid. Different seeds produce different noise.
    pub fn seed(mut self, seed: i64) -> Self {
        self.config.grid_seed = Random::mix_u64(seed as u64);
        self
    }
}

impl<A: Arch> Grid<2, A> {
    /// Creates an anchor for a grid region that can be used for call noise.
    ///
    /// # Parameters
    /// -`x`: Length of the grid region along the x-axis
    /// -`y`: Length of the grid region along the y-axis
    pub fn new(x: usize, y: usize) -> Self {
        let config = GridConfig {
            grid_size: [x, y],
            ..Default::default()
        };
        Self {
            config,
            _arch: PhantomData::<A>,
        }
    }

    /// Determines the position values provided to noise calls. This value represents
    /// the position of this grid region in grid units determined by its grid_size.
    /// A 32x32 grid at position `{ 1, 2 }` covers samples in the range `{ 32..64, 64..96 }`.
    ///
    /// # Default:
    /// `0.0`: x
    /// `0.0`: y
    pub fn grid_position(mut self, x: f64, y: f64) -> Self {
        self.config.position = [
            x * (self.config.grid_size[0] as f64),
            y * (self.config.grid_size[1] as f64),
        ];
        self
    }

    /// Determines the position values provided to noise calls. This value represents
    /// the position of first sample in each dimension. A 32x32 given the sample position
    /// `{ 32, 16 }` covers samples in the range `{ 32..64, 16..48 }`.
    ///
    /// # Default:
    /// `0.0`: x
    /// `0.0`: y
    pub fn sample_position(mut self, x: f64, y: f64) -> Self {
        self.config.position = [x, y];
        self
    }

    /// Determines the distance the sample space has until it starts repeating noise
    /// seamlessly. When values are left as None, noise does not repeat.
    ///
    /// # Default:
    /// - `x`: None
    /// - `y`: None
    pub fn tiling(mut self, x: Option<u32>, y: Option<u32>) -> Self {
        self.config.tiling = [x, y];
        self
    }
}

impl<A: Arch> Grid<3, A> {
    /// Creates an anchor for a grid region that can be used for call noise.
    ///
    /// # Parameters
    /// -`x`: Length of the grid region along the x-axis
    /// -`y`: Length of the grid region along the y-axis
    /// -`z`: Length of the grid region along the z-axis
    pub fn new(x: usize, y: usize, z: usize) -> Self {
        let config = GridConfig {
            grid_size: [x, y, z],
            ..Default::default()
        };
        Self {
            config,
            _arch: PhantomData::<A>,
        }
    }

    /// Determines the position values provided to noise calls. This value represents
    /// the position of this grid region in grid units determined by its grid_size.
    /// A 32x32x32 grid at position `{ 1, 2, 3 }` covers samples in the range
    /// `{ 32..64, 64..96, 96..128 }`.
    ///
    /// # Default:
    /// `0.0`: x
    /// `0.0`: y
    /// `0.0`: z
    pub fn grid_position(mut self, x: f64, y: f64, z: f64) -> Self {
        self.config.position = [
            x * (self.config.grid_size[0] as f64),
            y * (self.config.grid_size[1] as f64),
            z * (self.config.grid_size[2] as f64),
        ];
        self
    }

    /// Determines the position values provided to noise calls. This value represents
    /// the position of first sample in each dimension. A 32x32x32 given the sample position
    /// `{ 32, 16, 0 }` covers samples in the range `{ 32..64, 16..48, 0..32 }`.
    ///
    /// # Default:
    /// `0.0`: x
    /// `0.0`: y
    /// `0.0`: z
    pub fn sample_position(mut self, x: f64, y: f64, z: f64) -> Self {
        self.config.position = [x, y, z];
        self
    }

    /// Determines the distance the sample space has until it starts repeating noise
    /// seamlessly. When values are left as None, noise does not repeat.
    ///
    /// # Default:
    /// - `x`: None
    /// - `y`: None
    /// - `z`: None
    pub fn tiling(mut self, x: Option<u32>, y: Option<u32>, z: Option<u32>) -> Self {
        self.config.tiling = [x, y, z];
        self
    }
}

impl<const D: usize, A: Arch> Grid<D, A> {
    /// Loads a config a config to create a grid.
    pub fn from_config(config: GridConfig<D>) -> Self {
        Self {
            config,
            _arch: PhantomData::<A>,
        }
    }

    /// Creates a new builder to easily configure a grid region of noise.
    ///
    /// # Type Parameters
    /// - `C`: The algorithm to combine separate noise passes (octaves) together.
    /// - `G`: The algorithm to sample noise with.
    pub fn builder<C: Combiner, G: GridGenerator<D>>(&self) -> GridNoiseBuilder<D, C, G, A> {
        GridNoiseBuilder::from_config(self.config)
    }

    /// Creates a new builder using a custom octave list to configure
    /// a grid region of noise.
    ///
    /// # Type Parameters
    /// - `C`: The algorithm to combine separate noise passes (octaves) together.
    /// - `G`: The algorithm to sample noise with.
    pub fn builder_with_octaves<'a, C: Combiner, G: GridGenerator<D>>(
        &self,
        octave_list: &'a [Octave<D>],
    ) -> OctaveGridNoiseBuilder<'a, D, C, G, A> {
        OctaveGridNoiseBuilder::new(self.config, octave_list)
    }
}
