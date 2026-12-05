use std::fmt::Display;

/// Store 2D Point information
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Point<T> {
    x: T,
    y: T,
}

impl<T> Point<T> {
    /// Create new instance of Point
    pub fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

impl<T: Copy> Point<T> {
    /// Returns x coordinate.
    pub fn x(&self) -> T {
        self.x
    }

    /// Returns y coordinate.
    pub fn y(&self) -> T {
        self.y
    }
}

impl<T: Display> Display for Point<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},{}", self.x, self.y)
    }
}
