/**
 * Isoparametric shape functions and natural-coordinate gradients for the WebAster GPU
 * finite element library.
 *
 * CONVENTIONS
 * -----------
 * 1D SEG2/SEG3:
 *   Parent coordinate xi in [-1, 1]. End nodes at xi = -1 and xi = +1. SEG3 adds a
 *   mid-node at xi = 0 with standard quadratic Lagrange polynomials.
 *
 * 2D TRIA3/TRIA6:
 *   Reference triangle T = {(xi, eta) | xi >= 0, eta >= 0, xi + eta <= 1}. Corner nodes
 *   at (0,0), (1,0), (0,1). TRIA6 adds mid-side nodes at (1/2,0), (1/2,1/2), (0,1/2).
 *   Area coordinates L1 = 1 - xi - eta, L2 = xi, L3 = eta; TRIA6 uses the six-node
 *   quadratic triangle basis in L1,L2,L3.
 *
 * 2D QUAD4/QUAD8/QUAD9:
 *   Parent domain [-1, 1]^2 with (xi, eta) as tensor-product directions. QUAD4 is
 *   bilinear; QUAD9 is biquadratic; QUAD8 is the 8-node serendipity quad (omits the
 *   face-center node present in QUAD9).
 *
 * 3D TETRA4/TETRA10:
 *   Volume coordinates (xi, eta, zeta) with xi, eta, zeta >= 0 and xi + eta + zeta <= 1.
 *   Node 0 at the origin of the reference 4-node tetrahedron; TETRA10 adds six edge nodes
 *   at mid-edges of the reference tetrahedron.
 *
 * 3D HEXA8/HEXA20:
 *   Parent cube [-1, 1]^3. HEXA8 is trilinear; HEXA20 is the serendipity 20-node brick
 *   (tensor product of three 1D quadratics with the interior mode of HEXA27 removed).
 *
 * 3D PENTA6/PENTA15 (wedge / triangular prism):
 *   In-plane reference is the same as TRIA3/TRIA6; the third direction zeta is in [-1, 1]
 *   with bottom face at zeta = -1 and top face at zeta = +1. PENTA15 quadratic shape
 *   functions follow VTK vtkQuadraticWedge (parametric triangle coordinates r,s in [0,1]
 *   with r + s <= 1, and t in [0,1] along the prism generator); these are mapped to
 *   (xi, eta, zeta) used here.
 *
 * 3D PYRA5/PYRA13:
 *   Base is [-1,1]^2 in (xi, eta) at zeta = 0; apex at zeta = 1. Linear PYRA5 matches
 *   the product of QUAD4 on the base times a linear ramp in zeta plus the apex bubble.
 *   Quadratic PYRA13 follows VTK vtkQuadraticPyramid with an internal map from (xi, eta,
 *   zeta) to VTK's (r, s, t) in [-1,1]^3 (t = 2*zeta - 1).
 *
 * OUTPUT STORAGE
 * --------------
 *   N[a]                     : value at node a (0-based local numbering consistent with VTK
 *                              ordering for higher-order elements where VTK sources are used).
 *   dNdxi[a][0..2]           : derivatives w.r.t. xi, eta, zeta (unused components zeroed
 *                              for lower-dimensional parents).
 *
 * The dispatcher evaluateShapeFunctions() fills trailing dNdxi components with zero for
 * 1D/2D elements so callers can always index three columns.
 */

#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

enum class ElementType : int {
    UNKNOWN = 0,
    SEG2 = 10,
    SEG3 = 11,
    TRIA3 = 20,
    TRIA6 = 21,
    QUAD4 = 30,
    QUAD8 = 31,
    QUAD9 = 32,
    TETRA4 = 40,
    TETRA10 = 41,
    HEXA8 = 50,
    HEXA20 = 51,
    PENTA6 = 60,
    PENTA15 = 61,
    PYRA5 = 70,
    PYRA13 = 71
};

/** Maximum nodes among all supported types (HEXA20 / TETRA10 / PYRA13 / PENTA15). */
constexpr int kMaxShapeNodes = 20;

__device__ inline int element_max_nodes(ElementType t);

/** Legacy dispatcher used throughout assembly kernels (fills dNdxi[a][0..2]). */
__device__ void eval_shape_and_grad(ElementType t, float xi, float eta, float zeta, float* N, float (*dNdxi)[3],
                                     int& nNodes);

/**
 * Primary API: evaluate shape functions and derivatives w.r.t. natural coordinates.
 * Storage layout:
 *   - SEG/TRIA/QUAD: active components in columns 0..1 or 0..1, others zero.
 *   - 3D solids: columns 0,1,2 = dN/dxi, dN/deta, dN/dzeta (or volume coordinates).
 */
__device__ void evaluateShapeFunctions(ElementType t, float xi, float eta, float zeta, float* N, float (*dNdxi)[3],
                                      int& nNodes);

/* -------------------------------------------------------------------------- */
/* Explicit element routines (natural coordinates per convention in .cu)    */
/* -------------------------------------------------------------------------- */

/** 1D segment [-1,1]; derivatives w.r.t. xi only. */
__device__ void shape_SEG2(float xi, float* N, float dN[][1]);
__device__ void shape_SEG3(float xi, float* N, float dN[][1]);

/** Triangle reference: vertices (0,0),(1,0),(0,1); xi+eta <= 1. */
__device__ void shape_TRIA3(float xi, float eta, float* N, float dN[][2]);
__device__ void shape_TRIA6(float xi, float eta, float* N, float dN[][2]);

/** Quadrilateral [-1,1]^2 */
__device__ void shape_QUAD4(float xi, float eta, float* N, float dN[][2]);
__device__ void shape_QUAD8(float xi, float eta, float* N, float dN[][2]);
__device__ void shape_QUAD9(float xi, float eta, float* N, float dN[][2]);

/** Tetrahedron volume coordinates: xi,eta,zeta >= 0, xi+eta+zeta <= 1 (node0 at origin of volume coords). */
__device__ void shape_TETRA4(float xi, float eta, float zeta, float* N, float dN[][3]);
__device__ void shape_TETRA10(float xi, float eta, float zeta, float* N, float dN[][3]);

/** Hexahedron [-1,1]^3 */
__device__ void shape_HEXA8(float xi, float eta, float zeta, float* N, float dN[][3]);
__device__ void shape_HEXA20(float xi, float eta, float zeta, float* N, float dN[][3]);

/**
 * Wedge: triangle reference (xi,eta) with xi,eta >= 0, xi+eta <= 1; zeta in [-1,1]
 * (thickness direction, bottom zeta=-1, top zeta=+1).
 */
__device__ void shape_PENTA6(float xi, float eta, float zeta, float* N, float dN[][3]);
__device__ void shape_PENTA15(float xi, float eta, float zeta, float* N, float dN[][3]);

/**
 * Pyramid: base quad in [-1,1]^2 (xi,eta), zeta in [0,1] with apex at zeta=1.
 * (Matches linear PYRA5 implementation used elsewhere in this engine.)
 */
__device__ void shape_PYRA5(float xi, float eta, float zeta, float* N, float dN[][3]);

/**
 * Quadratic pyramid (13 nodes). Natural coords mapped internally to VTK reference
 * (r,s in [-1,1], t in [-1,1] with base t=-1, apex t=+1) — see VTK vtkQuadraticPyramid.
 */
__device__ void shape_PYRA13(float xi, float eta, float zeta, float* N, float dN[][3]);

} // namespace webaster::gpu
