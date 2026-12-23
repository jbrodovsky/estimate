//! Models for tests that run on any manifold and in either scalar.

use core::convert::Infallible;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, OVector, RealField, U3, Vector1, Vector2, Vector3};
use rand_core::{Rng, TryRng};

use crate::covariance::Dense;
use crate::manifold::so2::So2;
use crate::manifold::so3::{Right, So3};
use crate::manifold::{Manifold, Tangent};
use crate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
    StateMatrix, standard_normal,
};

/// A rotation, with the right perturbation.
pub type Attitude<T> = So3<T, Right>;

/// x ⊞ w with w ~ N(0, variance · I), on any manifold.
pub fn perturb<T, X, R>(state: &X, variance: &T, rng: &mut R) -> X
where
    T: RealField,
    X: Manifold<Scalar = T>,
    R: Rng,
    DefaultAllocator: Allocator<X::Dim>,
{
    let deviation = variance.clone().sqrt();
    let noise: Tangent<X> = OVector::<T, X::Dim>::from_fn(|_, _| standard_normal::<T, R>(rng) * deviation.clone());
    state.boxplus(&noise)
}

/// A random walk with this variance per step, on any manifold.
#[derive(Clone, Copy, Debug)]
pub struct Drift<T>(pub T);

impl<T: RealField, X: Manifold<Scalar = T>> ProcessModel<X> for Drift<T>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type Input = ();
}

impl<T: RealField, X: Manifold<Scalar = T>> GaussianProcess<X> for Drift<T>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition(&self, state: &X, _input: &()) -> X {
        state.clone()
    }
    fn process_noise(&self, _state: &X, _input: &()) -> StateMatrix<X> {
        StateMatrix::<X>::identity() * self.0.clone()
    }
}

impl<T: RealField, X: Manifold<Scalar = T>> LinearizeProcess<X> for Drift<T> where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>
{
}

/// Observes the whole state with this variance: a measurement on the state's own manifold.
#[derive(Clone, Copy, Debug)]
pub struct Whole<T>(pub T);

impl<T: RealField, X: Manifold<Scalar = T>> MeasurementModel<X> for Whole<T>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type Z = X;
}

impl<T: RealField, X: Manifold<Scalar = T>> GaussianMeasurement<X> for Whole<T>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn observe(&self, state: &X) -> X {
        state.clone()
    }
    fn measurement_noise(&self, _state: &X) -> StateMatrix<X> {
        StateMatrix::<X>::identity() * self.0.clone()
    }
}

impl<T: RealField, X: Manifold<Scalar = T>> LinearizeMeasurement<X> for Whole<T> where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>
{
}

/// A composite manifold: a heading and a position in the plane.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose<T: RealField> {
    /// The direction faced.
    pub heading: So2<T>,
    /// The place in the plane.
    pub position: Vector2<T>,
}

impl<T: RealField> Manifold for Pose<T> {
    type Scalar = T;
    type Dim = U3;
    fn boxplus(&self, delta: &Vector3<T>) -> Self {
        Self {
            heading: self.heading.boxplus(&Vector1::new(delta.x.clone())),
            position: self.position.boxplus(&Vector2::new(delta.y.clone(), delta.z.clone())),
        }
    }
    fn boxminus(&self, base: &Self) -> Vector3<T> {
        let turn = self.heading.boxminus(&base.heading);
        let shift = self.position.boxminus(&base.position);
        Vector3::new(turn.x.clone(), shift.x.clone(), shift.y.clone())
    }
}

/// A constant in either scalar.
pub fn scalar<T: RealField>(value: f64) -> T {
    nalgebra::convert(value)
}

/// The same variance in every direction.
///
/// # Panics
///
/// If the variance is not finite.
pub fn covariance<T: RealField, N: DimName>(variance: f64) -> Dense<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    Dense::new(nalgebra::OMatrix::<T, N, N>::identity() * scalar::<T>(variance)).unwrap()
}

/// A random number generator stuck on one 64-bit output.
#[derive(Clone, Copy, Debug)]
pub struct StuckRng(pub u64);

impl TryRng for StuckRng {
    type Error = Infallible;
    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(u32::try_from(self.0 >> 32).unwrap())
    }
    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        Ok(self.0)
    }
    fn try_fill_bytes(&mut self, destination: &mut [u8]) -> Result<(), Infallible> {
        for (byte, value) in destination.iter_mut().zip(self.0.to_le_bytes().into_iter().cycle()) {
            *byte = value;
        }
        Ok(())
    }
}
