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

/// Values given to variables, `X = x, Y = y`: at most one value per
/// variable, kept in the order they were given.
///
/// Levels of categorical variables are `Assignment<String>` (the default);
/// values of an SCM ([`crate::scm::Value`]) are `Assignment<Value>`.
/// Functions that take one accept any [`IntoAssignment`], so a slice of
/// pairs works as well as an `Assignment`:
///
/// ```
/// use why_data::types::{Assignment, AssignmentError, IntoAssignment};
///
/// # fn main() -> Result<(), AssignmentError> {
/// let mut a = Assignment::new();
/// a.insert("X", "1".to_string())?;
/// a.insert("X", "1".to_string())?; // the same value again is fine
/// assert_eq!(a.get("X").map(String::as_str), Some("1"));
///
/// assert_eq!([("X", "1")].as_slice().into_assignment()?, a);
/// assert_eq!(
///     (&[("X", "1"), ("X", "0")]).into_assignment(),
///     Err(AssignmentError::Conflict { variable: "X".into() })
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Assignment<V = String> {
    pairs: Vec<(String, V)>,
}

impl<V> Default for Assignment<V> {
    fn default() -> Self {
        Self { pairs: Vec::new() }
    }
}

impl<V> Assignment<V> {
    /// No values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The value of `variable`, if it has one.
    #[must_use]
    pub fn get(&self, variable: &str) -> Option<&V> {
        self.pairs.iter().find(|(k, _)| k == variable).map(|(_, v)| v)
    }

    /// Whether `variable` has a value.
    #[must_use]
    pub fn contains(&self, variable: &str) -> bool {
        self.get(variable).is_some()
    }

    /// The number of variables with a value.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether no variable has a value.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// The `(variable, value)` pairs, in the order they were given.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.pairs.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// The variables, in the order they were given.
    pub fn variables(&self) -> impl Iterator<Item = &str> {
        self.pairs.iter().map(|(k, _)| k.as_str())
    }

    /// Gives `variable` the value `value`.
    ///
    /// # Errors
    ///
    /// [`AssignmentError::Conflict`] if `variable` already has a different
    /// value; the assignment is then unchanged.
    pub fn insert(&mut self, variable: impl Into<String>, value: V) -> Result<(), AssignmentError>
    where
        V: PartialEq,
    {
        let variable = variable.into();
        match self.get(&variable) {
            Some(old) if *old == value => Ok(()),
            Some(_) => Err(AssignmentError::Conflict { variable }),
            None => {
                self.pairs.push((variable, value));
                Ok(())
            }
        }
    }

    fn try_from_pairs<K: Into<String>>(
        pairs: impl IntoIterator<Item = (K, V)>,
    ) -> Result<Self, AssignmentError>
    where
        V: PartialEq,
    {
        let mut out = Self::new();
        for (k, v) in pairs {
            out.insert(k, v)?;
        }
        Ok(out)
    }
}

impl Assignment<String> {
    /// The pairs as string slices, for code that wants `&[(&str, &str)]`.
    pub(crate) fn to_pairs(&self) -> Vec<(&str, &str)> {
        self.pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect()
    }
}

impl<V: Copy> Assignment<V> {
    /// The pairs with borrowed names, for code that wants `&[(&str, V)]`.
    pub(crate) fn to_value_pairs(&self) -> Vec<(&str, V)> {
        self.pairs.iter().map(|(k, v)| (k.as_str(), *v)).collect()
    }
}

/// Equal when the same variables have the same values, in any order.
impl<V: PartialEq> PartialEq for Assignment<V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<V: Eq> Eq for Assignment<V> {}

impl<'a, V> IntoIterator for &'a Assignment<V> {
    type Item = (&'a str, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (String, V)>, fn(&'a (String, V)) -> (&'a str, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.pairs.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// `X = x, Y = y`.
impl<V: Display> Display for Assignment<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (k, v)) in self.pairs.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{k} = {v}")?;
        }
        Ok(())
    }
}

/// An [`Assignment`] that could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AssignmentError {
    /// A variable was given two different values.
    Conflict {
        /// The variable.
        variable: String,
    },
}

impl Display for AssignmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict { variable } => {
                write!(f, "{variable} is given two different values")
            }
        }
    }
}

impl std::error::Error for AssignmentError {}

mod sealed {
    pub trait Sealed {}
}

/// Something that names values for variables: an [`Assignment`], or a slice
/// or array of `(variable, value)` pairs.
///
/// Functions take `impl IntoAssignment<String>` for levels and
/// `impl IntoAssignment<Value>` for SCM values, so callers can write
/// `&[("X", "1")]`, `&[]` or pass an `&Assignment`. The trait is sealed: it
/// is implemented for exactly those types, which is what lets the compiler
/// infer the element type of an empty `&[]`.
///
/// [`Value`]: crate::scm::Value
pub trait IntoAssignment<V>: sealed::Sealed {
    /// The assignment.
    ///
    /// # Errors
    ///
    /// [`AssignmentError::Conflict`] if a variable is given two different
    /// values. Giving one the same value twice is not an error.
    fn into_assignment(self) -> Result<Assignment<V>, AssignmentError>;
}

impl<V> sealed::Sealed for Assignment<V> {}
impl<V> IntoAssignment<V> for Assignment<V> {
    fn into_assignment(self) -> Result<Assignment<V>, AssignmentError> {
        Ok(self)
    }
}

impl<V> sealed::Sealed for &Assignment<V> {}
impl<V: Clone> IntoAssignment<V> for &Assignment<V> {
    fn into_assignment(self) -> Result<Assignment<V>, AssignmentError> {
        Ok(self.clone())
    }
}

impl sealed::Sealed for &[(&str, &str)] {}
impl IntoAssignment<String> for &[(&str, &str)] {
    fn into_assignment(self) -> Result<Assignment<String>, AssignmentError> {
        Assignment::try_from_pairs(self.iter().map(|(k, v)| (*k, (*v).to_string())))
    }
}

impl<const N: usize> sealed::Sealed for &[(&str, &str); N] {}
impl<const N: usize> IntoAssignment<String> for &[(&str, &str); N] {
    fn into_assignment(self) -> Result<Assignment<String>, AssignmentError> {
        self.as_slice().into_assignment()
    }
}

impl sealed::Sealed for &[(String, String)] {}
impl IntoAssignment<String> for &[(String, String)] {
    fn into_assignment(self) -> Result<Assignment<String>, AssignmentError> {
        Assignment::try_from_pairs(self.iter().map(|(k, v)| (k.as_str(), v.clone())))
    }
}

impl sealed::Sealed for &[(&str, crate::scm::Value)] {}
impl IntoAssignment<crate::scm::Value> for &[(&str, crate::scm::Value)] {
    fn into_assignment(self) -> Result<Assignment<crate::scm::Value>, AssignmentError> {
        Assignment::try_from_pairs(self.iter().copied())
    }
}

impl<const N: usize> sealed::Sealed for &[(&str, crate::scm::Value); N] {}
impl<const N: usize> IntoAssignment<crate::scm::Value> for &[(&str, crate::scm::Value); N] {
    fn into_assignment(self) -> Result<Assignment<crate::scm::Value>, AssignmentError> {
        self.as_slice().into_assignment()
    }
}

impl sealed::Sealed for &Vec<(&str, &str)> {}
impl IntoAssignment<String> for &Vec<(&str, &str)> {
    fn into_assignment(self) -> Result<Assignment<String>, AssignmentError> {
        self.as_slice().into_assignment()
    }
}

impl sealed::Sealed for &Vec<(&str, crate::scm::Value)> {}
impl IntoAssignment<crate::scm::Value> for &Vec<(&str, crate::scm::Value)> {
    fn into_assignment(self) -> Result<Assignment<crate::scm::Value>, AssignmentError> {
        self.as_slice().into_assignment()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scm::Value;

    #[test]
    fn insert_rejects_conflicts_and_keeps_the_assignment() {
        let mut a: Assignment = [("X", "1"), ("Y", "0")].as_slice().into_assignment().unwrap();
        assert_eq!(
            a.insert("X", "0".into()),
            Err(AssignmentError::Conflict { variable: "X".into() })
        );
        assert_eq!(a.get("X").map(String::as_str), Some("1"));
        assert_eq!(a.len(), 2);
        assert_eq!(a.to_string(), "X = 1, Y = 0");
        assert_eq!(a.variables().collect::<Vec<_>>(), ["X", "Y"]);
    }

    #[test]
    fn equality_ignores_order() {
        let a = (&[("X", "1"), ("Y", "0")]).into_assignment().unwrap();
        let b = (&[("Y", "0"), ("X", "1")]).into_assignment().unwrap();
        let c = (&[("Y", "1"), ("X", "1")]).into_assignment().unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
        let v = (&[("X", Value::Bool(true)), ("X", Value::Bool(true))]).into_assignment().unwrap();
        assert_eq!(v.len(), 1);
    }
}
