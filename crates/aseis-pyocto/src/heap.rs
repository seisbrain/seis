//! A heap that orders equal items as libstdc++'s `std::priority_queue`
//! does (`std::push_heap`, `std::pop_heap`), so that octree nodes with
//! equal pick counts, and stations at equal distances, are visited in the
//! original's order. Rust's `BinaryHeap` sifts differently and would visit
//! ties in another order, which can change which event takes a contested
//! pick first.

/// A max-heap under `less` (the top is an item no other is greater than).
pub(crate) struct StdHeap<T> {
    items: Vec<T>,
}

impl<T> StdHeap<T> {
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    pub(crate) fn clear(&mut self) {
        self.items.clear();
    }

    /// `push_back` and `std::push_heap` (`__push_heap` from the last slot).
    pub(crate) fn push(&mut self, value: T, less: impl Fn(&T, &T) -> bool) {
        self.items.push(value);
        let hole = self.items.len() - 1;
        self.sift_up(hole, 0, &less);
    }

    /// `std::pop_heap` and `pop_back`: the top item.
    pub(crate) fn pop(&mut self, less: impl Fn(&T, &T) -> bool) -> Option<T> {
        let len = self.items.len();
        if len > 1 {
            // __pop_heap: the last item goes into the hole left by the top,
            // which __adjust_heap moves down to a leaf and back up.
            self.items.swap(0, len - 1);
            self.adjust(len - 1, &less);
        }
        self.items.pop()
    }

    /// `__push_heap`: move the item at `hole` up while its parent is less.
    fn sift_up(&mut self, mut hole: usize, top: usize, less: &impl Fn(&T, &T) -> bool) {
        while hole > top {
            let parent = (hole - 1) / 2;
            if less(&self.items[parent], &self.items[hole]) {
                self.items.swap(hole, parent);
                hole = parent;
            } else {
                break;
            }
        }
    }

    /// `__adjust_heap(first, 0, len, value)` with the value at the root:
    /// the hole goes down along the greater children (the left one unless
    /// it is less than the right) to a leaf, then the value goes up.
    fn adjust(&mut self, len: usize, less: &impl Fn(&T, &T) -> bool) {
        let mut hole = 0;
        let mut second = 0;
        while second < (len - 1) / 2 {
            second = 2 * (second + 1);
            if less(&self.items[second], &self.items[second - 1]) {
                second -= 1;
            }
            self.items.swap(hole, second);
            hole = second;
        }
        if len.is_multiple_of(2) && second == (len - 2) / 2 {
            second = 2 * (second + 1);
            self.items.swap(hole, second - 1);
            hole = second - 1;
        }
        self.sift_up(hole, 0, less);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn by_key(a: &(usize, usize), b: &(usize, usize)) -> bool {
        a.0 < b.0
    }

    /// The libstdc++ algorithms of `stl_heap.h` on (key, id) pairs, with
    /// copies into the hole, for comparison.
    fn reference_push(v: &mut Vec<(usize, usize)>, x: (usize, usize)) {
        v.push(x);
        let mut hole = v.len() - 1;
        while hole > 0 {
            let parent = (hole - 1) / 2;
            if v[parent].0 < x.0 {
                v[hole] = v[parent];
                hole = parent;
            } else {
                break;
            }
        }
        v[hole] = x;
    }

    fn reference_pop(v: &mut Vec<(usize, usize)>) -> Option<(usize, usize)> {
        let len = v.len();
        if len > 1 {
            let n = len - 1;
            let value = v[n];
            v[n] = v[0];
            let mut hole = 0;
            let mut second = 0;
            while second < (n - 1) / 2 {
                second = 2 * (second + 1);
                if v[second].0 < v[second - 1].0 {
                    second -= 1;
                }
                v[hole] = v[second];
                hole = second;
            }
            if n.is_multiple_of(2) && second == (n - 2) / 2 {
                second = 2 * (second + 1);
                v[hole] = v[second - 1];
                hole = second - 1;
            }
            while hole > 0 {
                let parent = (hole - 1) / 2;
                if v[parent].0 < value.0 {
                    v[hole] = v[parent];
                    hole = parent;
                } else {
                    break;
                }
            }
            v[hole] = value;
        }
        v.pop()
    }

    #[test]
    fn pops_in_order() {
        let mut h = StdHeap::new();
        for k in [3usize, 1, 4, 1, 5, 9, 2, 6] {
            h.push(k, |a, b| a < b);
        }
        assert_eq!(h.len(), 8);
        let mut out = Vec::new();
        while let Some(k) = h.pop(|a, b| a < b) {
            out.push(k);
        }
        assert_eq!(out, vec![9, 6, 5, 4, 3, 2, 1, 1]);
        h.push(1, |a, b| a < b);
        h.clear();
        assert_eq!(h.len(), 0);
    }

    proptest! {
        /// Ties come out in libstdc++'s order for any mix of pushes and pops.
        #[test]
        fn matches_libstdcxx(ops in proptest::collection::vec(proptest::option::of(0usize..4), 0..200)) {
            let mut h = StdHeap::new();
            let mut r = Vec::new();
            for (id, op) in ops.into_iter().enumerate() {
                match op {
                    Some(k) => {
                        h.push((k, id), by_key);
                        reference_push(&mut r, (k, id));
                    }
                    None => prop_assert_eq!(h.pop(by_key), reference_pop(&mut r)),
                }
            }
            while let Some(x) = reference_pop(&mut r) {
                prop_assert_eq!(h.pop(by_key), Some(x));
            }
            prop_assert_eq!(h.len(), 0);
        }
    }
}
