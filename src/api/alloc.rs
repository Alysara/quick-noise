/// A buffer that uses the stack if the size is `N` or less,
/// otherwise uses a heap allocation.
pub struct SmartBuffer<T: Default+ Clone +Copy, const N: usize> {
    pub stack: [T; N],
    pub heap: Vec<T>,
}

impl<T: Default + Copy + Clone, const N: usize> SmartBuffer<T, N> {
    pub fn new() -> Self {
        Self {
            stack: [T::default(); N],
            heap: Vec::new(),
        }
    }

    pub fn get_slice_mut(&mut self, size: usize) -> &mut [T] {
        if size < N {
            &mut self.stack[0..size]
        } else {
            self.heap = vec![T::default(); size];
            self.heap.as_mut_slice()
        }
    }
}
