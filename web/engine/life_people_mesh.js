// The townsfolk's bodies: one carved, faceted figure that holds every part any of them wears (coats, skirts, hats,
// umbrellas, lanterns, the lamplighter's pole), drawn instanced in ONE draw; each instance shows only its own parts
// (a bit mask: the others collapse to a point) in its own palette. The walk, the sitting down, the umbrella opening
// and the head turning are done here in the vertex stage, by bones that are only a pivot height and an angle each;
// seated, the coats and skirts are not bent by bones but blended to a seated place baked into each vertex.
//
// The town is unlit (all its light is baked into vertex colours), so the figures light themselves: the baked lanterns'
// light at the chest (L.lightAt, per instance from the CPU) on faceted Lambert, the bake's cool sky / ground fill,
// a little moon, and a warm rim where a lamp stands behind the figure as seen from the camera. Then the same fog and
// highlight knee as the baked materials, and an exact velocity for TRAA (the pose is evaluated twice: this frame's
// and last frame's state).
//
// Rest pose: feet at y 0, the figure looks along +z, +x is its left; 1.75 m tall before the instance's scale.

import * as THREE from 'three';
import { Fn, attribute, uniform, vec3, vec4, float, sin, cos, mix, select, max, clamp, smoothstep, normalize, cross, dot,
	dFdx, dFdy, cameraPosition, positionWorld, pow, floor, mrt, output, Discard, If, screenCoordinate, varying, exp2, mod,
	interleavedGradientNoise, abs } from 'three/tsl';

export const BONE = { BODY: 0, HEAD: 1, LEGL: 2, LEGR: 3, ARML: 4, ARMR: 5, HEM: 6, UMB: 7, LANT: 8, POLE: 9, SKIRT: 10 };
export const PART = { LEGS: 0, TORSO: 1, ARMS: 2, HEAD: 3, COAT: 4, SKIRT: 5, SHAWL: 6, CAPE: 7, BOWLER: 8, TOPHAT: 9, CAP: 10,
	WIDEHAT: 11, BONNET: 12, KEPI: 13, UMBRELLA: 14, LANTERN: 15, POLE: 16, JACKET: 17, COLLAR: 18, BUSTLE: 19, HAIR: 20, BUN: 21 };
export const SLOT = { COAT: 0, LOWER: 1, HAT: 2, ACCENT: 3, SKIN: 4, DARK: 5, GLOW: 6, WOOD: 7, HAIR: 8 };

// joints of the rest pose (m)
export const J = { HIP: 0.93, KNEE: 0.5, SHO: 1.44, ELB: 1.13, NECK: 1.52, ARMX: 0.215 };
const ANCHOR_R = [ - J.ARMX - 0.005, 0.79, 0.02 ], ANCHOR_L = [ J.ARMX + 0.005, 0.79, 0.02 ];
const UTOP = 1.0; // umbrella: top of the canopy over its handle (the right hand)
// seated, the hip is this much over the seat (the thighs rest on it rather than in it); the life side puts the hip at
// the seat's height h by lifting the figure by h - 0.47 hs, so the body sinks by HIP - 0.47 - SEAT_UP
const SEAT_UP = 0.055;
// seated, a carried lantern stands on the lap: where its hand anchor goes then (its base just over the skirt)
const LAP_LANTERN = [ 0.045, J.HIP - SEAT_UP + 0.17 + 0.285, 0.27 ];
const VSTRIDE = 12; // floats per vertex: position 3, rig 4, info 2, seated position 3

// ---------------------------------------------------------------------------------------------- the carving
function buildBody() {

	const v = [];
	let cur = { bone: 0, part: 0, slot: 0, y1: 0, y2: 0, jointed: false };
	const set = ( o ) => { cur = Object.assign( {}, cur, o ); };
	// a vertex: its rest position, its rig, and where it lies when the figure is seated (p.s; the clothes that drape
	// over the lap have one, everything else is posed by its bones and repeats its rest position here)
	const vert = ( p ) => {

		const j = cur.jointed && p[ 1 ] < cur.y2 - 1e-4 ? 1 : 0;
		const s = p.s || p;
		v.push( p[ 0 ], p[ 1 ], p[ 2 ], cur.bone, j, cur.y1, cur.y2, cur.part, cur.slot, s[ 0 ], s[ 1 ], s[ 2 ] );

	};
	const same = ( a, b ) => Math.abs( a[ 0 ] - b[ 0 ] ) + Math.abs( a[ 1 ] - b[ 1 ] ) + Math.abs( a[ 2 ] - b[ 2 ] ) < 1e-6;
	const tri = ( a, b, c ) => { if ( same( a, b ) || same( b, c ) || same( a, c ) ) return; vert( a ); vert( b ); vert( c ); };
	// rings [ y, rx, rz, cx, cz ] around the y axis, `n` sides starting at angle `rot`; caps on request.
	// xf( p, i, k, a ) reshapes a vertex (ring i, side k at angle a); seat( p, i, k, a ) gives its seated place
	const lathe = ( rings, n, { rot = 0, top = false, bottom = false, xf = null, seat = null } = {} ) => {

		const R = rings.map( ( [ y, rx, rz, cx = 0, cz = 0 ], i ) => {

			const ring = [];
			for ( let k = 0; k < n; k ++ ) {

				const a = rot + k / n * Math.PI * 2;
				let p = [ cx + rx * Math.sin( a ), y, cz + rz * Math.cos( a ) ];
				if ( xf ) p = xf( p, i, k, a );
				if ( seat ) p.s = seat( p, i, k, a );
				ring.push( p );

			}

			return ring;

		} );
		for ( let i = 0; i + 1 < R.length; i ++ ) for ( let k = 0; k < n; k ++ ) {

			const a = R[ i ][ k ], b = R[ i ][ ( k + 1 ) % n ], c = R[ i + 1 ][ ( k + 1 ) % n ], d = R[ i + 1 ][ k ];
			tri( a, b, c ); tri( a, c, d );

		}

		const cap = ( ring ) => {

			const avg = ( f ) => ring.reduce( ( s, p ) => { const q = f( p ); return [ s[ 0 ] + q[ 0 ] / n, s[ 1 ] + q[ 1 ] / n, s[ 2 ] + q[ 2 ] / n ]; }, [ 0, 0, 0 ] );
			const c = avg( ( p ) => p );
			if ( seat ) c.s = avg( ( p ) => p.s );
			for ( let k = 0; k < n; k ++ ) tri( ring[ k ], ring[ ( k + 1 ) % n ], c );

		};

		if ( bottom ) cap( R[ 0 ] );
		if ( top ) cap( R[ R.length - 1 ] );

	};
	const tilt = ( o, ax, ang ) => ( p ) => { // rotate about the x axis through o (ax 'x') or z axis ('z')

		const y = p[ 1 ] - o[ 1 ], z = p[ 2 ] - o[ 2 ], x = p[ 0 ] - o[ 0 ], c = Math.cos( ang ), s = Math.sin( ang );
		if ( ax === 'x' ) return [ p[ 0 ], o[ 1 ] + y * c - z * s, o[ 2 ] + y * s + z * c ];
		return [ o[ 0 ] + x * c - y * s, o[ 1 ] + x * s + y * c, p[ 2 ] ];

	};

	// legs (trousers, boots): hip -> knee -> ankle, 6 sides
	for ( const s of [ 1, - 1 ] ) {

		const x = 0.095 * s;
		set( { bone: s > 0 ? BONE.LEGL : BONE.LEGR, part: PART.LEGS, slot: SLOT.LOWER, y1: J.HIP, y2: J.KNEE, jointed: true } );
		lathe( [ [ J.HIP + 0.02, 0.085, 0.09, x ], [ J.KNEE + 0.02, 0.066, 0.07, x ], [ 0.12, 0.052, 0.055, x, - 0.005 ] ], 6, { rot: 0.5 } );
		set( { slot: SLOT.DARK } );
		lathe( [ [ 0.0, 0.05, 0.1, x, 0.045 ], [ 0.07, 0.05, 0.1, x, 0.045 ], [ 0.13, 0.05, 0.055, x, 0 ] ], 5, { top: false, bottom: true, rot: 0 } );

	}

	// torso: hips, waist, chest, shoulders (a fitted coat / jacket / bodice: the coat colour)
	set( { bone: BONE.BODY, part: PART.TORSO, slot: SLOT.COAT, y1: 0, y2: 0, jointed: false } );
	lathe( [ [ 0.86, 0.165, 0.115 ], [ 1.04, 0.145, 0.1, 0, 0.005 ], [ 1.27, 0.18, 0.115, 0, 0.01 ], [ 1.42, 0.2, 0.1 ], [ J.NECK - 0.01, 0.075, 0.07 ] ], 6, { rot: Math.PI / 6, bottom: true } );
	// the neck (skin) and a collar
	set( { slot: SLOT.SKIN, part: PART.HEAD } );
	lathe( [ [ J.NECK - 0.02, 0.045, 0.045 ], [ J.NECK + 0.06, 0.04, 0.042 ] ], 5 );

	// head: whittled, 8 sides with a ridge down the middle of the face (the side at angle 0): a chin that juts and a jaw
	// that narrows to it, a mouth, the nose (the ridge pushed out), the eyes a little sunk under a brow, the forehead,
	// a crown that rounds over to the back. Per ring: y, rx, rz, cz, the ridge pushed forward, the cheeks' (+-45 deg)
	// depth and width
	set( { bone: BONE.HEAD, part: PART.HEAD, slot: SLOT.SKIN } );
	const HEAD = [
		[ 1.546, 0.046, 0.046, - 0.006, 0, 1, 1 ], // under the jaw, into the neck
		[ 1.574, 0.057, 0.061, 0.016, 0.014, 1.0, 0.8 ], // chin
		[ 1.607, 0.073, 0.079, 0.012, 0.0, 1.0, 0.9 ], // mouth, the jaw
		[ 1.64, 0.083, 0.09, 0.007, 0.004, 1.04, 1.0 ], // the cheekbones
		[ 1.69, 0.089, 0.098, 0.0, 0.007, 1.06, 1.0 ], // brow
		[ 1.73, 0.08, 0.088, - 0.008, 0, 1, 1 ], // forehead
		[ 1.757, 0.056, 0.064, - 0.012, 0, 1, 1 ],
		[ 1.773, 0, 0, - 0.012, 0, 1, 1 ],
	];
	const headXf = ( p, i, k ) => {

		const [ , , , cz, ridge, cd, cw ] = HEAD[ i ];
		if ( k === 0 ) return [ p[ 0 ], p[ 1 ], p[ 2 ] + ridge ];
		if ( k === 1 || k === 7 ) return [ p[ 0 ] * cw, p[ 1 ], cz + ( p[ 2 ] - cz ) * cd ];
		return p;

	};
	lathe( HEAD.map( ( [ y, rx, rz, cz ] ) => [ y, rx, rz, 0, cz ] ), 8, { rot: 0, xf: headXf } );
	// the nose: a little wedge on the ridge, from under the brow to over the mouth
	{

		const top = [ 0, 1.676, 0.098 ], tip = [ 0, 1.628, 0.12 ], l = [ 0.015, 1.619, 0.092 ], r = [ - 0.015, 1.619, 0.092 ];
		tri( top, l, tip ); tri( top, tip, r ); tri( l, r, tip );

	}

	// hair: a cap over the back, the sides and the top of the head (its front edge lifted to a hairline over the
	// forehead); a bun for the ladies
	set( { bone: BONE.HEAD, part: PART.HAIR, slot: SLOT.HAIR } );
	lathe( [ [ 1.588, 0.076, 0.088, 0, - 0.014 ], [ 1.635, 0.09, 0.1, 0, - 0.008 ], [ 1.695, 0.098, 0.108, 0, - 0.006 ], [ 1.733, 0.088, 0.097, 0, - 0.012 ], [ 1.761, 0.064, 0.073, 0, - 0.016 ], [ 1.786, 0.0, 0.0, 0, - 0.018 ] ], 8,
		{ rot: 0, xf: ( p ) => p[ 2 ] > 0.03 && p[ 1 ] < 1.725 ? [ p[ 0 ] * 0.9, Math.max( p[ 1 ], 1.712 ), 0.03 + ( p[ 2 ] - 0.03 ) * 0.6 ] : p } );
	set( { part: PART.BUN } );
	lathe( [ [ 1.69, 0.0, 0.0, 0, - 0.09 ], [ 1.72, 0.05, 0.045, 0, - 0.11 ], [ 1.77, 0.045, 0.04, 0, - 0.105 ], [ 1.79, 0.0, 0.0, 0, - 0.09 ] ], 5 );

	// arms: shoulder -> elbow -> wrist, a mitten of a hand
	for ( const s of [ 1, - 1 ] ) {

		const x = J.ARMX * s, xi = ( J.ARMX + 0.012 ) * s;
		set( { bone: s > 0 ? BONE.ARML : BONE.ARMR, part: PART.ARMS, slot: SLOT.COAT, y1: J.SHO, y2: J.ELB, jointed: true } );
		lathe( [ [ J.SHO + 0.03, 0.05, 0.06, x * 0.96 ], [ J.ELB + 0.01, 0.048, 0.052, xi ], [ 0.86, 0.04, 0.045, xi, 0.01 ] ], 5, { rot: 0.3 } );
		set( { slot: SLOT.SKIN } );
		lathe( [ [ 0.86, 0.033, 0.04, xi, 0.01 ], [ 0.79, 0.03, 0.045, xi, 0.015 ], [ 0.75, 0.0, 0.0, xi, 0.015 ] ], 4, { rot: 0.4 } );

	}

	// Seated, the clothes below the waist are not posed by bones but laid out (each vertex has its seated place, the
	// shader blends to it with the sitting): at the hips they lie on the seat, then they ride over the thighs (a
	// flattened arch, its back on the seat under them) to the knees, and a skirt then falls as a curtain in front of
	// the shins, its back kept forward of the seat's front edge. The seated frame is the rest frame with the legs bent
	// (thighs along +z at hip height, shins straight down from the knee at z 0.43); the seat's top is ST.
	const ST = J.HIP - SEAT_UP, THIGH = 0.43;
	const arch = ( c ) => Math.pow( Math.max( c, 0 ), 0.7 ); // 1 on top of the lap, 0 at its sides and under it
	// a ring over the lap at depth z0 (+ dz forward on top), half width w, its top `lift` over the seat
	const lap = ( a, w, z0, dz, lift, drop = 0 ) => {

		const s = Math.sin( a ), c = Math.cos( a );
		return [ w * s, ST + 0.012 + lift * arch( c ) - drop * Math.max( c, 0 ), z0 + dz * c ];

	};
	// a ring hanging in front of the shins at height y: its back (c -1) just behind the shins, ahead of the seat
	const curtain = ( a, w, y, zc, r ) => [ w * Math.sin( a ), y, zc + r * Math.cos( a ) ];

	// the long overcoat's skirt: waist to below the knee, flared, open below; seated: over the lap to the knees
	set( { bone: BONE.HEM, part: PART.COAT, slot: SLOT.COAT, y1: J.HIP, y2: J.KNEE, jointed: true } );
	lathe( [ [ 1.06, 0.152, 0.108, 0, 0.004 ], [ 0.8, 0.2, 0.15, 0, - 0.01 ], [ 0.62, 0.225, 0.17, 0, - 0.02 ], [ 0.38, 0.245, 0.19, 0, - 0.03 ] ], 7, { rot: Math.PI / 7,
		seat: ( p, i, k, a ) => [ p, lap( a, 0.215, 0.025, 0.16, 0.15 ), lap( a, 0.235, THIGH * 0.62, 0.02, 0.16 ), lap( a, 0.245, THIGH + 0.02, 0.07, 0.165, 0.04 ) ][ i ] } );
	// a short jacket's hem (the worker's): waist to hip
	set( { part: PART.JACKET, bone: BONE.HEM } );
	lathe( [ [ 1.06, 0.152, 0.108, 0, 0.004 ], [ 0.82, 0.19, 0.135 ] ], 7, { rot: Math.PI / 7,
		seat: ( p, i, k, a ) => i === 0 ? p : lap( a, 0.2, 0.03, 0.15, 0.15 ) } );

	// the long skirt: waist to the ground, bell shaped, 8 sides
	set( { bone: BONE.SKIRT, part: PART.SKIRT, slot: SLOT.LOWER, y1: J.HIP, y2: J.KNEE, jointed: true } );
	lathe( [ [ 1.05, 0.14, 0.1, 0, 0.005 ], [ 0.86, 0.2, 0.17, 0, - 0.01 ], [ 0.7, 0.228, 0.2, 0, - 0.018 ], [ 0.55, 0.255, 0.23, 0, - 0.025 ], [ 0.38, 0.273, 0.251, 0, - 0.028 ], [ 0.22, 0.29, 0.27, 0, - 0.03 ], [ 0.015, 0.305, 0.29, 0, - 0.03 ] ], 8, { rot: Math.PI / 8, bottom: true,
		seat: ( p, i, k, a ) => [
			p,
			lap( a, 0.215, 0.02, 0.165, 0.15 ), // round the hips, on the seat, rising onto the thighs
			lap( a, 0.25, THIGH * 0.6, 0.02, 0.16 ),
			lap( a, 0.262, THIGH + 0.01, 0.1, 0.16, 0.03 ), // over the knees
			curtain( a, 0.27, ST - 0.07, THIGH + 0.045, 0.12 ), // falling in front of the shins
			curtain( a, 0.285, ST - 0.25, THIGH + 0.05, 0.13 ),
			curtain( a, 0.3, 0.47, THIGH + 0.055, 0.14 ),
		][ i ] } );
	// a bustle at the back of the skirt (period silhouette); seated, pressed flat on the seat behind
	set( { part: PART.BUSTLE } );
	lathe( [ [ 1.05, 0.1, 0.06, 0, - 0.08 ], [ 0.95, 0.15, 0.1, 0, - 0.14 ], [ 0.78, 0.16, 0.08, 0, - 0.15 ], [ 0.62, 0.0, 0.0, 0, - 0.13 ] ], 5, { rot: 0,
		seat: ( p ) => [ p[ 0 ] * 1.12, ST + 0.014 + ( p[ 1 ] - 0.62 ) / 0.43 * ( 1.05 - ST - 0.014 ), p[ 2 ] * 0.5 - 0.06 ] } );

	// shawl over the shoulders, a point down the back
	set( { bone: BONE.BODY, part: PART.SHAWL, slot: SLOT.ACCENT, y1: 0, y2: 0, jointed: false } );
	lathe( [ [ J.NECK + 0.01, 0.085, 0.08 ], [ 1.4, 0.235, 0.135, 0, - 0.005 ], [ 1.22, 0.25, 0.15, 0, - 0.01 ] ], 7, { rot: 0, xf: ( p ) => [ p[ 0 ], p[ 1 ] - ( p[ 1 ] < 1.3 ? Math.max( 0, - p[ 2 ] ) * 0.9 : 0 ), p[ 2 ] ] } );
	// cape: shoulders to the waist (the watchman's)
	set( { part: PART.CAPE, slot: SLOT.COAT } );
	lathe( [ [ J.NECK + 0.02, 0.085, 0.08 ], [ 1.42, 0.245, 0.15 ], [ 1.15, 0.31, 0.22, 0, - 0.01 ], [ 1.0, 0.33, 0.24, 0, - 0.015 ] ], 8, { rot: Math.PI / 8 } );
	// a high collar / scarf (accent)
	set( { part: PART.COLLAR, slot: SLOT.ACCENT } );
	lathe( [ [ J.NECK - 0.03, 0.09, 0.085 ], [ J.NECK + 0.05, 0.065, 0.065 ] ], 6, { rot: Math.PI / 6 } );

	// hats (on the head bone)
	set( { bone: BONE.HEAD, part: PART.BOWLER, slot: SLOT.HAT, y1: 0, y2: 0, jointed: false } );
	lathe( [ [ 1.715, 0.155, 0.17 ], [ 1.735, 0.15, 0.165 ], [ 1.735, 0.1, 0.11 ], [ 1.8, 0.1, 0.11 ], [ 1.845, 0.07, 0.075 ], [ 1.86, 0, 0 ] ], 8, { rot: Math.PI / 8, bottom: true } );
	set( { part: PART.TOPHAT } );
	lathe( [ [ 1.715, 0.16, 0.175 ], [ 1.73, 0.15, 0.165 ], [ 1.73, 0.095, 0.105 ], [ 1.94, 0.103, 0.112 ] ], 8, { rot: Math.PI / 8, bottom: true, top: true } );
	set( { part: PART.CAP } );
	lathe( [ [ 1.69, 0.1, 0.11, 0, 0 ], [ 1.75, 0.12, 0.13, 0, 0.02 ], [ 1.78, 0.09, 0.1, 0, 0.02 ] ], 7, { rot: 0, top: true } );
	lathe( [ [ 1.69, 0.085, 0.07, 0, 0.1 ], [ 1.705, 0.085, 0.07, 0, 0.1 ] ], 5, { top: true, bottom: true } ); // the peak
	set( { part: PART.WIDEHAT } );
	lathe( [ [ 1.725, 0.24, 0.26, 0, 0.01 ], [ 1.745, 0.235, 0.255, 0, 0.01 ], [ 1.745, 0.1, 0.11 ], [ 1.82, 0.095, 0.105 ], [ 1.84, 0.0, 0.0 ] ], 9, { rot: 0, bottom: true, xf: tilt( [ 0, 1.73, 0 ], 'x', - 0.12 ) } );
	set( { part: PART.BONNET } );
	// (its front is pressed back inside the head, so the face shows)
	lathe( [ [ 1.56, 0.11, 0.1, 0, - 0.03 ], [ 1.66, 0.125, 0.12, 0, - 0.02 ], [ 1.75, 0.11, 0.11, 0, - 0.01 ], [ 1.8, 0.06, 0.06, 0, - 0.02 ], [ 1.81, 0, 0, 0, - 0.02 ] ], 7, { rot: 0, xf: ( p ) => [ p[ 0 ], p[ 1 ], p[ 2 ] > 0.0 ? p[ 2 ] * 0.3 : p[ 2 ] ] } );
	{

		// the brim: an arch framing the face, flaring forward from the bonnet's edge
		const n = 8, t0 = 1.8, C = [ 0, 1.665 ];
		const at = ( t, r, ry, z ) => [ r * Math.sin( t ), C[ 1 ] + ry * Math.cos( t ), z ];
		for ( let k = 0; k < n; k ++ ) {

			const ta = - t0 + 2 * t0 * k / n, tb = - t0 + 2 * t0 * ( k + 1 ) / n;
			const a = at( ta, 0.108, 0.118, 0.03 ), b = at( tb, 0.108, 0.118, 0.03 ), c = at( tb, 0.15, 0.158, 0.105 ), d = at( ta, 0.15, 0.158, 0.105 );
			tri( a, b, c ); tri( a, c, d );

		}

	}
	set( { part: PART.KEPI } );
	lathe( [ [ 1.7, 0.105, 0.115 ], [ 1.86, 0.095, 0.1, 0, - 0.015 ] ], 7, { rot: 0, top: true, xf: tilt( [ 0, 1.7, 0 ], 'x', - 0.08 ) } );
	set( { slot: SLOT.DARK } );
	lathe( [ [ 1.7, 0.09, 0.075, 0, 0.1 ], [ 1.712, 0.09, 0.075, 0, 0.1 ] ], 5, { top: true, bottom: true, xf: tilt( [ 0, 1.7, 0.05 ], 'x', 0.3 ) } );

	// the umbrella, around its handle in the right hand (vertical; the shader tilts it and opens / furls the canopy)
	const [ ax, ay, az ] = ANCHOR_R;
	set( { bone: BONE.UMB, part: PART.UMBRELLA, slot: SLOT.DARK } );
	lathe( [ [ ay - 0.05, 0.012, 0.012, ax, az ], [ ay + UTOP + 0.06, 0.009, 0.009, ax, az ] ], 4, { top: true, bottom: true } );
	set( { slot: SLOT.DARK } );
	{

		// 8 ribs: the canopy is an octagonal dome with the panels sagging a little between the ribs
		const n = 8, top = ay + UTOP, rings = [ [ 0.0, 0.0 ], [ 0.27, 0.075 ], [ 0.47, 0.2 ], [ 0.53, 0.3 ] ];
		const P = rings.map( ( [ r, d ] ) => { const ring = []; for ( let k = 0; k < n; k ++ ) { const a = k / n * Math.PI * 2; ring.push( [ ax + r * Math.sin( a ), top - d, az + r * Math.cos( a ) ] ); } return ring; } );
		const mid = ( a, b, sag ) => [ ( a[ 0 ] + b[ 0 ] ) / 2 - ( ( a[ 0 ] + b[ 0 ] ) / 2 - ax ) * sag, ( a[ 1 ] + b[ 1 ] ) / 2 - sag * 0.15, ( a[ 2 ] + b[ 2 ] ) / 2 - ( ( a[ 2 ] + b[ 2 ] ) / 2 - az ) * sag ];
		for ( let i = 0; i + 1 < P.length; i ++ ) for ( let k = 0; k < n; k ++ ) {

			const a = P[ i ][ k ], b = P[ i ][ ( k + 1 ) % n ], c = P[ i + 1 ][ ( k + 1 ) % n ], d = P[ i + 1 ][ k ];
			const m = mid( d, c, i === 2 ? 0.08 : 0.03 ); // the edge between two ribs: a scallop
			tri( a, b, c ); tri( a, c, m ); tri( a, m, d );

		}

	}

	// the hand lantern, hanging from the left hand: a little caged glass box with a hood and a ring
	{

		const [ lx, ly, lz ] = ANCHOR_L, h = ly - 0.07;
		set( { bone: BONE.LANT, part: PART.LANTERN, slot: SLOT.WOOD } );
		lathe( [ [ h, 0.012, 0.012, lx, lz ], [ ly + 0.02, 0.012, 0.012, lx, lz ] ], 3 ); // the bail
		lathe( [ [ h - 0.01, 0.0, 0.0, lx, lz ], [ h - 0.045, 0.065, 0.065, lx, lz ], [ h - 0.06, 0.065, 0.065, lx, lz ] ], 4, { rot: Math.PI / 4, bottom: false } ); // hood
		lathe( [ [ h - 0.2, 0.06, 0.06, lx, lz ], [ h - 0.215, 0.06, 0.06, lx, lz ] ], 4, { rot: Math.PI / 4, bottom: true, top: true } ); // base
		set( { slot: SLOT.GLOW } );
		lathe( [ [ h - 0.2, 0.048, 0.048, lx, lz ], [ h - 0.06, 0.052, 0.052, lx, lz ] ], 4, { rot: Math.PI / 4 } ); // the glass, lit

	}

	// the lamplighter's pole: from below the right hand up 2.4 m, with the little wick-flame at its tip
	{

		const [ px, py, pz ] = ANCHOR_R;
		set( { bone: BONE.POLE, part: PART.POLE, slot: SLOT.WOOD } );
		lathe( [ [ py - 0.35, 0.014, 0.014, px, pz ], [ py + 2.05, 0.011, 0.011, px, pz ] ], 4, { bottom: true } );
		lathe( [ [ py + 2.03, 0.022, 0.022, px, pz ], [ py + 2.12, 0.018, 0.018, px, pz + 0.03 ], [ py + 2.16, 0.0, 0.0, px, pz + 0.06 ] ], 4 ); // the hook
		set( { slot: SLOT.GLOW } );
		lathe( [ [ py + 2.0, 0.0, 0.0, px, pz + 0.035 ], [ py + 2.025, 0.012, 0.012, px, pz + 0.035 ], [ py + 2.06, 0.0, 0.0, px, pz + 0.035 ] ], 4 );

	}

	return new Float32Array( v );

}

// count the triangles a figure with this mask shows
export function trianglesOf( data, mask ) {

	let n = 0;
	for ( let i = 0; i < data.length; i += VSTRIDE * 3 ) if ( mask & ( 1 << data[ i + 7 ] ) ) n ++;
	return n;

}

// ---------------------------------------------------------------------------------------------- the meshes
// instance layout (floats): see STRIDE / OFF; everything per instance is in one buffer, rewritten every frame for the
// people out (packed at the front).
export const STRIDE = 36;
export const OFF = { POS: 0, PREV: 4, ANIM: 8, PANIM: 12, ANIM2: 16, LIGHT: 20, LDIR: 24, SHAPE: 28, PAL: 32 };

export function createFigures( L, maxCount ) {

	const { eng } = L;
	const data = buildBody();
	const vbuf = new THREE.InterleavedBuffer( data, VSTRIDE );
	const ibuf = new THREE.InstancedInterleavedBuffer( new Float32Array( Math.max( 1, maxCount ) * STRIDE ), STRIDE, 1 );
	ibuf.setUsage( THREE.DynamicDrawUsage );

	const geo = new THREE.InstancedBufferGeometry();
	geo.setAttribute( 'position', new THREE.InterleavedBufferAttribute( vbuf, 3, 0 ) );
	geo.setAttribute( 'rig', new THREE.InterleavedBufferAttribute( vbuf, 4, 3 ) );
	geo.setAttribute( 'info', new THREE.InterleavedBufferAttribute( vbuf, 2, 7 ) );
	geo.setAttribute( 'seat', new THREE.InterleavedBufferAttribute( vbuf, 3, 9 ) );
	const inst = ( geo ) => { for ( const [ k, o ] of Object.entries( OFF ) ) geo.setAttribute( 'i' + k.toLowerCase(), new THREE.InterleavedBufferAttribute( ibuf, 4, o ) ); };
	inst( geo );
	geo.instanceCount = 0;
	geo.boundingSphere = new THREE.Sphere( new THREE.Vector3(), 1e6 );

	// uniforms the CPU sets every frame
	const U = {
		curVP: uniform( new THREE.Matrix4() ), prevVP: uniform( new THREE.Matrix4() ), frame: uniform( 0 ), time: uniform( 0 ),
		kLamp: uniform( 1.25 ), kAmb: uniform( 0.05 ), kMoon: uniform( 0.02 ), kRim: uniform( 1.2 ), glow: uniform( new THREE.Color( 2.4, 1.05, 0.3 ) ),
		swayK: uniform( L.reduceMotion ? 0 : 1 ), wind: uniform( 0 ),
	};
	const look = L.look || {};
	const sky = look.sky || [ 0.33, 0.4, 0.6 ], ground = look.ground || [ 0.16, 0.15, 0.2 ], moonCol = look.moon_col || [ 0.62, 0.68, 0.87 ];
	const md = new THREE.Vector3( ...( look.moon_dir || [ - 0.45, 0.62, 0.35 ] ) ).normalize();

	const a = ( n, t = 'vec4' ) => attribute( n, t );
	const iPos = a( 'ipos' ), iPrev = a( 'iprev' ), iAnim = a( 'ianim' ), iPAnim = a( 'ipanim' ), iAnim2 = a( 'ianim2' ),
		iLight = a( 'ilight' ), iLDir = a( 'ildir' ), iShape = a( 'ishape' ), iPal = a( 'ipal' );
	const rig = a( 'rig' ), info = a( 'info', 'vec2' ), p0 = a( 'position', 'vec3' ), pSeat = a( 'seat', 'vec3' );

	// rotations: rotX forward-positive (a vector pointing down swings to +z), rotY yaw (+z turns to +x), rotZ roll
	const rotX = ( v, ang ) => { const c = cos( ang ), s = sin( ang ); return vec3( v.x, v.y.mul( c ).add( v.z.mul( s ) ), v.z.mul( c ).sub( v.y.mul( s ) ) ); };
	const rotY = ( v, ang ) => { const c = cos( ang ), s = sin( ang ); return vec3( v.x.mul( c ).add( v.z.mul( s ) ), v.y, v.z.mul( c ).sub( v.x.mul( s ) ) ); };
	const rotZ = ( v, ang ) => { const c = cos( ang ), s = sin( ang ); return vec3( v.x.mul( c ).sub( v.y.mul( s ) ), v.x.mul( s ).add( v.y.mul( c ) ), v.z ); };
	const joint = ( p, a1, a2, j, y1, y2 ) => {

		const k = vec3( 0, y2, 0 ), h = vec3( 0, y1, 0 );
		const q = select( j.greaterThan( 0.5 ), rotX( p.sub( k ), a2 ).add( k ), p );
		return rotX( q.sub( h ), a1 ).add( h );

	};

	const bone = rig.x, jf = rig.y, y1 = rig.z, y2 = rig.w, part = info.x, slot = info.y;
	const isB = ( b ) => abs( bone.sub( b ) ).lessThan( 0.5 );
	const hold = iAnim2.x, umb = iAnim2.y, hunch = iAnim2.z, pole = iAnim2.w;
	const hs = iShape.x, ws = iShape.y, mask = iShape.z, headK = iShape.w;
	const lant = mod( floor( mask.div( exp2( float( PART.LANTERN ) ) ) ), 2 );

	// the pose for one state (phase, stride, sit, head yaw), at a place (x, ground y, z, yaw): world position
	const pose = ( st, at ) => {

		const ph = st.x, A = st.y, sit = st.z, hy = st.w;
		const sA = sin( ph ), cA = cos( ph );
		const thL = A.mul( sA ), thR = thL.negate();
		const walk = smoothstep( 0.02, 0.15, A );
		let p = p0;
		// a child's head is larger for its body
		p = select( isB( BONE.HEAD ), p.sub( vec3( 0, J.NECK, 0 ) ).mul( headK ).add( vec3( 0, J.NECK, 0 ) ), p );
		// the umbrella furls: the canopy's ribs fold down along the shaft
		{

			const rel = p.sub( vec3( ...ANCHOR_R ) );
			const r = vec3( rel.x, 0, rel.z ), d = float( UTOP ).sub( rel.y ).max( 0 ); // (depth under the top)
			const canopy = smoothstep( 0.0, 0.02, float( 0.32 ).sub( d ) ).mul( step01( rel.y.sub( 0.3 ) ) );
			const furl = vec3( 0, UTOP, 0 ).add( normalize3( r ).mul( d.mul( 0.12 ).add( 0.012 ) ) ).sub( vec3( 0, d.mul( 2.2 ), 0 ) );
			const opened = mix( furl, rel, umb.max( 0.0 ) );
			p = select( isB( BONE.UMB ).and( canopy.greaterThan( 0.5 ) ), opened.add( vec3( ...ANCHOR_R ) ), p );

		}
		p = select( isB( BONE.HEAD ), rotY( p.sub( vec3( 0, J.NECK, 0 ) ), hy ).add( vec3( 0, J.NECK, 0 ) ), p );

		// the limbs
		const half = 1.5708;
		const kneeL = mix( A.mul( - 1.3 ).mul( max( cA, 0 ) ), - half, sit ), kneeR = mix( A.mul( - 1.3 ).mul( max( cA.negate(), 0 ) ), - half, sit );
		const hipL = mix( thL, half, sit ), hipR = mix( thR, half, sit );
		const swL = thL.mul( - 0.75 ).mul( float( 1 ).sub( lant.mul( 0.7 ) ) ), swR = thR.mul( - 0.75 );
		// (seated, the upper arms hang and the hands rest beside the thighs)
		const shL = mix( swL.add( lant.mul( 0.08 ) ), 0.15, sit ), elL = mix( swL.max( 0 ).mul( 0.5 ).add( 0.15 ).add( lant.mul( 0.3 ) ), 1.02, sit );
		const shR0 = mix( swR, 0.15, sit ), elR0 = mix( swR.max( 0 ).mul( 0.5 ).add( 0.15 ), 1.02, sit );
		const shR = mix( shR0, mix( 0.12, 1.15, pole ), hold ), elR = mix( elR0, mix( 1.3, 0.55, pole ), hold );
		// coat and skirt hems follow the leg on their side, more the lower they hang; sitting, they are laid over the
		// lap (each vertex's seated place, blended in with the sitting)
		const cloth = isB( BONE.HEM ).or( isB( BONE.SKIRT ) );
		const k = smoothstep( - 0.12, 0.12, p.x ), depth = clamp( y1.sub( p.y ).div( 0.45 ), 0, 1 );
		const hemA = mix( thR, thL, k ).mul( depth ).mul( select( isB( BONE.SKIRT ), 0.22, 0.55 ) ).mul( float( 1 ).sub( sit ) );

		const a1 = select( isB( BONE.LEGL ), hipL, select( isB( BONE.LEGR ), hipR, select( isB( BONE.ARML ), shL, select( isB( BONE.ARMR ), shR,
			select( cloth, hemA, 0 ) ) ) ) );
		const a2 = select( isB( BONE.LEGL ), kneeL, select( isB( BONE.LEGR ), kneeR, select( isB( BONE.ARML ), elL, select( isB( BONE.ARMR ), elR, 0 ) ) ) );
		p = joint( p, a1, a2, select( cloth, float( 0 ), jf ), y1, y2 );
		p = select( cloth, mix( p, pSeat, sit ), p );

		// what the hands carry hangs (or stands) from where the hand is now
		const anR = joint( vec3( ...ANCHOR_R ), shR, elR, float( 1 ), float( J.SHO ), float( J.ELB ) );
		const anL = joint( vec3( ...ANCHOR_L ), shL, elL, float( 1 ), float( J.SHO ), float( J.ELB ) );
		const relR = p.sub( vec3( ...ANCHOR_R ) );
		const umbP = rotZ( rotX( relR, float( - 0.22 ).sub( hunch.mul( 0.15 ) ) ), U.wind.mul( 0.25 ).sub( 0.17 ) ).add( anR );
		const poleP = rotX( relR, mix( 0.45, 0.1, pole ) ).add( anR );
		const lanP = mix( rotX( p.sub( vec3( ...ANCHOR_L ) ), thL.mul( 0.25 ).mul( U.swayK ) ).add( anL ), p.sub( vec3( ...ANCHOR_L ) ).add( vec3( ...LAP_LANTERN ) ), sit ); // (seated: on the lap)
		p = select( isB( BONE.UMB ), umbP, select( isB( BONE.POLE ), poleP, select( isB( BONE.LANT ), lanP, p ) ) );

		// the upper body leans (hunched in the rain, forward when walking) and rolls with the steps
		const upper = select( isB( BONE.BODY ), smoothstep( 0.86, 1.0, p0.y ), select( isB( BONE.LEGL ).or( isB( BONE.LEGR ) ).or( isB( BONE.HEM ) ).or( isB( BONE.SKIRT ) ), 0, 1 ) );
		const lean = hunch.mul( 0.2 ).add( A.mul( 0.1 ) ).mul( upper );
		const roll = sA.mul( mix( 0.02, 0.035, walk ) ).mul( U.swayK ).mul( upper );
		const hip = vec3( 0, J.HIP, 0 );
		p = rotZ( rotX( p.sub( hip ), lean ), roll ).add( hip );
		// the body sinks a little at each step as the stance leg tilts (so the foot stays down), and onto the seat
		const bob = cos( thL ).sub( 1 ).mul( J.HIP ).mul( mix( 0.5, 1, U.swayK ) ).sub( sit.mul( J.HIP - 0.47 - SEAT_UP ) );
		p = p.add( vec3( sA.mul( 0.018 ).mul( walk ).mul( U.swayK ), bob, 0 ) );
		// this figure's size, then into the street
		p = vec3( p.x.mul( ws ), p.y, p.z.mul( ws ) ).mul( hs );
		const on = mod( floor( mask.div( exp2( part ) ) ), 2 ).mul( select( abs( part.sub( PART.UMBRELLA ) ).lessThan( 0.5 ), step01( umb.sub( 0.01 ) ), 1 ) );
		return rotY( p, at.w ).add( at.xyz ).add( vec3( 0, iLDir.w.mul( sit ), 0 ) ).mul( on ).add( at.xyz.mul( float( 1 ).sub( on ) ) );

	};

	const posCur = pose( iAnim, iPos ).toVar( 'pCur' );
	const posPrev = pose( iPAnim, iPrev );
	const vCur = varying( U.curVP.mul( vec4( posCur, 1 ) ), 'vCur' );
	const vPrev = varying( U.prevVP.mul( vec4( posPrev, 1 ) ), 'vPrev' );

	// the colour of this vertex's part (per instance palette: four sRGB colours packed 8:8:8)
	const unpack = ( c ) => pow( vec3( floor( c.div( 65536 ) ), mod( floor( c.div( 256 ) ), 256 ), mod( c, 256 ) ).div( 255 ), vec3( 2.2 ) );
	const SKIN = new THREE.Color( 0.3, 0.21, 0.165 ), DARK = new THREE.Color( 0.022, 0.022, 0.026 ), WOOD = new THREE.Color( 0.05, 0.035, 0.022 ), HAIR = new THREE.Color( 0.045, 0.03, 0.022 );
	const sl = ( n ) => abs( slot.sub( n ) ).lessThan( 0.5 );
	const albedo = varying( select( sl( SLOT.COAT ), unpack( iPal.x ), select( sl( SLOT.LOWER ), unpack( iPal.y ), select( sl( SLOT.HAT ), unpack( iPal.z ),
		select( sl( SLOT.ACCENT ), unpack( iPal.w ), select( sl( SLOT.SKIN ), vec3( SKIN.r, SKIN.g, SKIN.b ), select( sl( SLOT.WOOD ), vec3( WOOD.r, WOOD.g, WOOD.b ), select( sl( SLOT.HAIR ), vec3( HAIR.r, HAIR.g, HAIR.b ), vec3( DARK.r, DARK.g, DARK.b ) ) ) ) ) ) ) ), 'vAlb' );
	const glowing = varying( select( sl( SLOT.GLOW ), 1, 0 ), 'vGlow' );
	// the lanterns' light falls off a little down the body (the lamps hang above)
	const grad = varying( mix( 0.75, 1.1, clamp( p0.y.div( 1.8 ), 0, 1 ) ), 'vGrad' );

	const mat = new THREE.MeshBasicNodeMaterial( { side: THREE.DoubleSide, fog: false } );
	mat.positionNode = posCur;
	mat.colorNode = Fn( () => {

		const fade = iLight.w;
		If( fade.lessThan( interleavedGradientNoise( screenCoordinate.xy.add( U.frame.mul( 5.588 ) ) ).mul( 0.98 ).add( 0.01 ) ), () => { Discard(); } );
		const P = positionWorld;
		const n0 = normalize( cross( dFdx( P ), dFdy( P ) ) );
		const V = normalize( cameraPosition.sub( P ) );
		const N = select( dot( n0, V ).lessThan( 0 ), n0.negate(), n0 );
		const E = iLight.xyz.mul( grad ).mul( eng.HDR ? eng.HDR.lamp : 1 ), Ld = iLDir.xyz;
		const lam = dot( N, Ld ).mul( 0.85 ).add( 0.15 ).max( 0 ); // (a little wrap: a figure is cloth, not stone)
		const alb = albedo;
		const diff = alb.mul( E ).mul( lam ).mul( U.kLamp.div( Math.PI ) );
		const fill = mix( vec3( ...ground ), vec3( ...sky ), N.y.mul( 0.5 ).add( 0.5 ) ).mul( U.kAmb ).mul( eng.HDR ? eng.HDR.amb : 1 );
		const moon = vec3( ...moonCol ).mul( dot( N, vec3( md.x, md.y, md.z ) ).max( 0 ) ).mul( U.kMoon );
		// the lit edge: where the lamp is behind the figure, its outline catches the light
		const rimF = pow( float( 1 ).sub( dot( N, V ).max( 0 ) ), 3 );
		const back = smoothstep( - 0.1, 0.7, dot( Ld, V.negate() ) );
		const rim = E.mul( rimF ).mul( back ).mul( U.kRim.div( Math.PI ) ).mul( alb.mul( 0.6 ).add( 0.12 ) );
		let c = diff.add( alb.mul( fill ) ).add( alb.mul( moon ) ).add( rim );
		const flick = sin( U.time.mul( 13.0 ).add( iShape.w.mul( 40 ) ) ).mul( 0.04 ).add( sin( U.time.mul( 7.3 ).add( iPos.x ) ).mul( 0.05 ) ).add( 1 );
		const g = U.glow.mul( flick );
		c = mix( c, eng.emit ? eng.emit( g, float( 1 ) ) : g, glowing );
		c = mix( c, eng.FOG.color, eng.fogAmount() );
		return eng.knee ? eng.knee( c, glowing ) : c;

	} )();
	const vel = vCur.xy.div( vCur.w ).sub( vPrev.xy.div( vPrev.w ) );
	if ( new URLSearchParams( location.search ).get( 'pp_vel' ) !== '0' ) mat.mrtNode = mrt( { output, velocity: vel } ); // (checking: ?pp_vel=0, three's own)

	const mesh = new THREE.Mesh( geo, mat );
	mesh.frustumCulled = false;
	mesh.name = 'life.people';

	// ------------------------------------------------------------------ the contact shadows: a soft dark blob under each
	const bgeo = new THREE.InstancedBufferGeometry();
	const quad = new Float32Array( [ - 1, 0, - 1, 1, 0, 1, 1, 0, - 1, - 1, 0, - 1, - 1, 0, 1, 1, 0, 1 ] );
	bgeo.setAttribute( 'position', new THREE.BufferAttribute( quad, 3 ) );
	inst( bgeo );
	bgeo.instanceCount = 0;
	bgeo.boundingSphere = new THREE.Sphere( new THREE.Vector3(), 1e6 );
	const bmat = new THREE.MeshBasicNodeMaterial( { transparent: true, depthWrite: false, fog: false, side: THREE.FrontSide } );
	const q = attribute( 'position', 'vec3' );
	const blobAt = ( at, st ) => {

		const A = st.y, sit = st.z, hsz = iShape.x;
		const local = vec3( q.x.mul( hsz.mul( iShape.y ).mul( 0.3 ).add( A.mul( 0.08 ) ) ), 0, q.z.mul( hsz.mul( 0.34 ).add( A.mul( 0.25 ) ) ).add( sit.mul( 0.22 ) ) );
		return rotY( local, at.w ).add( at.xyz ).add( vec3( 0, 0.018, 0 ) );

	};
	const bCur = blobAt( iPos, iAnim );
	bmat.positionNode = bCur;
	const bq = varying( q.xz, 'vQ' );
	bmat.colorNode = vec3( 0 );
	bmat.opacityNode = smoothstep( 1.0, 0.15, dot( bq, bq ) ).mul( 0.55 ).mul( iLight.w ).mul( float( 1 ).sub( iAnim.z.mul( 0.4 ) ) );
	// (the ground under the blob does not move: its velocity is the camera's alone)
	const gC = varying( U.curVP.mul( vec4( bCur, 1 ) ), 'vbC' ), gP = varying( U.prevVP.mul( vec4( bCur, 1 ) ), 'vbP' );
	bmat.mrtNode = mrt( { output, velocity: gC.xy.div( gC.w ).sub( gP.xy.div( gP.w ) ) } );
	const blobs = new THREE.Mesh( bgeo, bmat );
	blobs.frustumCulled = false;
	blobs.renderOrder = 1;
	blobs.name = 'life.people.blobs';

	return {
		mesh, blobs, geo, bgeo, ibuf, U, data,
		setCount( n ) { geo.instanceCount = n; bgeo.instanceCount = n; ibuf.clearUpdateRanges(); ibuf.addUpdateRange( 0, Math.max( 1, n ) * STRIDE ); ibuf.needsUpdate = true; },
		dispose() { geo.dispose(); bgeo.dispose(); mat.dispose(); bmat.dispose(); },
	};

}

// (helpers for the pose: a hard step, a normalize that copes with zero)
function step01( x ) { return select( x.greaterThan( 0 ), float( 1 ), float( 0 ) ); }
function normalize3( v ) { return v.div( max( v.length(), 1e-5 ) ); }

// ---------------------------------------------------------------------------------------------- palettes
const hex = ( s ) => parseInt( s.slice( 1 ), 16 );
export const WOOL = {
	charcoal: hex( '#2c2c30' ), black: hex( '#1b1b1f' ), navy: hex( '#232c45' ), slate: hex( '#3b4452' ), green: hex( '#243b2e' ),
	oxblood: hex( '#4f2222' ), umber: hex( '#4c3a29' ), brown: hex( '#5c4431' ), ochre: hex( '#8a6c34' ), cream: hex( '#bcae8e' ),
	grey: hex( '#5a5a5c' ), plum: hex( '#41303f' ), moss: hex( '#4a4d33' ), rust: hex( '#6e3a24' ), taupe: hex( '#6b5f52' ), dove: hex( '#8a8580' ),
};
