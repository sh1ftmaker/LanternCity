// life_weather.js - everything that falls, drifts or flies over the baked town: rain, splashes and drips, the mist
// and the sky of the weather, sheet lightning, moths at the lamps, leaves in the gusts, bats round the tower.
//
// The town is unlit (its light is baked into vertex colours), so all of this shades itself in the scene's own linear
// units: a drop, a ring, a moth is lit by the same lanterns the bake was lit with (L.lights, the nearest few each
// frame in a uniform array, or L.lightAt on the CPU), with the bake's falloff. Rain is almost invisible in the dark
// and glitters where it crosses lamplight - a drop between the lamps is not drawn at all.
//
// Five draw calls at most (rain, splashes + drips, moths, bats, leaves), each one instanced mesh whose motion is in
// the vertex stage (rain, moths, bats) or a few hundred instances moved on the CPU (splashes, drips, leaves).
//
// Two things about the frame they are drawn into:
//  - they are on layer 1, which only the walker's camera sees: the planar mirror of the wet paving and the cube
//    probe draw the town with cameras of their own (layer 0) and leave all this out - a streak of rain in the mirror
//    image would be a second streak for nothing, and that image is the dearest pass of the frame.
//  - TRAA keeps a running mean of every pixel; a drop that is somewhere else every frame would be averaged down to a
//    tenth of itself and smeared. Each material here writes a velocity that throws the history out (off the screen)
//    over its own quad - drawn a pixel and a half wider than what shows, so the 3x3 neighbourhood TRAA takes its
//    velocity from is all ours - and the pixel shows this frame's colour. Blended materials leave the `wet` target as
//    it is (its blend mode is the material's and our alpha there is 0).

import * as THREE from 'three';
import {
	Fn, Loop, attribute, uniform, uniformArray, varying, vec2, vec3, vec4, float, mrt,
	cameraPosition, normalize, cross, dot, length, max, min, abs, pow, sin, cos, floor, fract, mix, smoothstep, select, saturate, exp,
} from 'three/tsl';

const LAYER = 1; // only the walker's camera sees it
const NL = 16; // lanterns lighting the rain (the strongest near the camera, every frame)
const NM = 24; // lamp heads with moths
const TAU = Math.PI * 2;

export async function init( L ) {

	const eng = L.eng, W = L.weather, camera = eng.camera, renderer = eng.renderer;
	const tier = L.tier, reduce = L.reduceMotion;
	const traaOn = !! ( L.bake && L.bake.tier && L.bake.tier.traa );
	const objects = [], materials = [], geometries = [];
	const rnd = mulberry( 7331 );

	camera.layers.enable( LAYER );

	// --- what the materials share
	const uT = uniform( 0 ); // seconds, the page's clock (the CPU spawns splashes on it)
	const uPx = uniform( 0.0016 ); // metres one pixel spans at 1 m (2 tan( fov / 2 ) / drawing buffer height)
	const fogKeep = () => float( 1 ).sub( eng.fogAmount ? eng.fogAmount() : float( 0 ) );
	// TRAA: this pixel's history is not ours, show it as it is now (see the head of the file)
	const fresh = ( m ) => { if ( traaOn ) m.mrtNode = mrt( { velocity: vec4( 8, 8, 0, 0 ) } ); };
	const additive = ( m ) => { m.transparent = true; m.blending = THREE.AdditiveBlending; m.depthWrite = false; m.depthTest = true; m.side = THREE.DoubleSide; m.forceSinglePass = true; m.fog = false; m.toneMapped = false; }; // (one pass: additive light needs no back-to-front order)
	const add = ( mesh, order ) => { mesh.frustumCulled = false; mesh.layers.set( LAYER ); mesh.renderOrder = order; mesh.matrixAutoUpdate = false; eng.scene.add( mesh ); objects.push( mesh ); materials.push( mesh.material ); geometries.push( mesh.geometry ); return mesh; };

	// --- the lanterns near the camera, for the rain: [ x, y, z, range ] and [ r, g, b, 0 ], three's frame
	const LP = uniformArray( Array.from( { length: NL }, () => new THREE.Vector4( 0, - 1e4, 0, 1 ) ), 'vec4' );
	const LC = uniformArray( Array.from( { length: NL }, () => new THREE.Vector4() ), 'vec4' );
	const lights = L.lights || [];
	const lum = lights.map( ( l ) => 0.2126 * l[ 3 ] + 0.7152 * l[ 4 ] + 0.0722 * l[ 5 ] );
	const pickIdx = new Int32Array( 256 ), pickScore = new Float32Array( 256 );
	const pickLights = ( cx, cy, cz ) => {

		// the strongest at the camera's place over the volume the rain fills: lum / ( d^2 + 30 ), within reach
		let n = 0;
		for ( let i = 0; i < lights.length; i ++ ) {

			const l = lights[ i ], dx = l[ 0 ] - cx, dy = l[ 1 ] - cy, dz = l[ 2 ] - cz;
			const d2 = dx * dx + dy * dy + dz * dz, R = Math.min( l[ 6 ], 26 ) + 14;
			if ( d2 > R * R ) continue;
			const s = lum[ i ] / ( d2 + 30 );
			if ( n < 256 ) { pickIdx[ n ] = i; pickScore[ n ] = s; n ++; } else break;

		}

		// partial selection of the best NL
		for ( let k = 0; k < NL; k ++ ) {

			let b = - 1, bs = 0;
			for ( let j = k; j < n; j ++ ) if ( pickScore[ j ] > bs ) { bs = pickScore[ j ]; b = j; }
			const P = LP.array[ k ], C = LC.array[ k ];
			if ( b < 0 ) { P.set( 0, - 1e4, 0, 1 ); C.set( 0, 0, 0, 0 ); continue; }
			const i = pickIdx[ b ]; pickIdx[ b ] = pickIdx[ k ]; pickScore[ b ] = pickScore[ k ]; pickIdx[ k ] = i; pickScore[ k ] = bs;
			const l = lights[ i ];
			P.set( l[ 0 ], l[ 1 ], l[ 2 ], Math.min( l[ 6 ], 26 ) );
			C.set( l[ 3 ], l[ 4 ], l[ 5 ], 0 );

		}

	};

	// what the lanterns send to a drop at p seen along v (unit, camera -> drop): the bake's falloff, times a phase that
	// is strong where the lamp stands behind the drop (a lit drop is a bright line against the lamp, faint beside it)
	const uPhase = uniform( 2.2 );
	const lampLight = Fn( ( [ p, v ] ) => {

		const acc = vec3( 0 ).toVar();
		Loop( NL, ( { i } ) => {

			const l = LP.element( i ), c = LC.element( i );
			const e = l.xyz.sub( p );
			const d2 = max( dot( e, e ), 0.25 );
			const q2 = d2.div( l.w.mul( l.w ) );
			const w = max( float( 1 ).sub( q2.mul( q2 ) ), 0 );
			const g = max( dot( v, e.div( d2.sqrt() ) ), 0 );
			const ph = float( 0.3 ).add( pow( g, 6 ).mul( uPhase ) ).add( pow( g, 40 ).mul( uPhase ).mul( 2 ) );
			acc.addAssign( c.rgb.mul( w.mul( w ).div( d2 ).mul( ph ) ) );

		} );
		return acc;

	} );

	// ================================================================== what stands over the pavement
	// Under an awning, in a gate's passage and on the cafe's terrace it does not rain: a box each (three's frame:
	// centre x, z, the height it keeps dry up to; the way it faces, half its width, half its depth).
	const covers = [];
	{

		const S = L.city.spots || {};
		const cover = ( s, out, hw, hd, top ) => covers.push( { x: s.pos[ 0 ] + s.face[ 0 ] * out, y: s.pos[ 1 ] + s.face[ 1 ] * out, fx: s.face[ 0 ], fy: s.face[ 1 ], hw, hd, top } );
		for ( const s of S.awning || [] ) cover( s, 0.55, ( s.width || 3 ) / 2, 0.6, s.pos[ 2 ] );
		for ( const s of S.gate || [] ) cover( s, 0, 1.9, 2.1, s.pos[ 2 ] + 5.2 );
		for ( const s of S.cafe || [] ) cover( s, 1.6, ( s.width || 12 ) / 2, 1.7, s.pos[ 2 ] + 3.1 );

	}

	const covered = ( x, y, z ) => { // (town frame)

		for ( const c of covers ) {

			const dx = x - c.x, dy = y - c.y;
			if ( z < c.top && Math.abs( dx * c.fx + dy * c.fy ) < c.hd && Math.abs( dx * c.fy - dy * c.fx ) < c.hw ) return true;

		}

		return false;

	};
	const NCV = Math.max( 1, covers.length );
	const CV0 = uniformArray( Array.from( { length: NCV }, ( _, i ) => { const c = covers[ i ]; return c ? new THREE.Vector4( c.x, - c.y, c.top, 0 ) : new THREE.Vector4( 0, 0, - 1e4, 0 ); } ), 'vec4' );
	const CV1 = uniformArray( Array.from( { length: NCV }, ( _, i ) => { const c = covers[ i ]; return c ? new THREE.Vector4( c.fx, - c.fy, c.hw, c.hd ) : new THREE.Vector4( 1, 0, 0, 0 ); } ), 'vec4' );
	const underCover = Fn( ( [ p ] ) => {

		const hit = float( 0 ).toVar();
		Loop( NCV, ( { i } ) => {

			const a = CV0.element( i ), b = CV1.element( i );
			const d = p.xz.sub( a.xy );
			const al = abs( dot( d, b.xy ) ), ac = abs( dot( d, vec2( b.y.negate(), b.x ) ) );
			hit.assign( select( al.lessThan( b.w ).and( ac.lessThan( b.z ) ).and( p.y.lessThan( a.z ) ), float( 1 ), hit ) );

		} );
		return hit;

	} );

	// ================================================================== rain
	// Streaks in two boxes that follow the camera, a near one (12 m) and a far one (44 m); a drop's place is its seed
	// in the box plus how far the air has carried all drops (uDrift, times its own speed), wrapped round the camera.
	// So the rain stands in the world as one walks through it, and nothing slides with the view.
	const DROPS = Math.max( 0, L.budget.drops | 0 );
	const uDrift = uniform( new THREE.Vector3() ), uVel = uniform( new THREE.Vector3( 0, - 8, 0 ) );
	const uNear = uniform( new THREE.Vector3( 12, 9, 12 ) ), uFar = uniform( new THREE.Vector3( 44, 22, 44 ) );
	const uFwd = uniform( new THREE.Vector3( 0, 0, - 1 ) );
	const uShutter = uniform( 0.05 ), uThin = uniform( 0.0016 ), uRainK = uniform( 0.05 ), uAmb = uniform( new THREE.Color( 0.0011, 0.0014, 0.0022 ) ), uRainOn = uniform( 1 );
	let rain = null;
	if ( DROPS > 0 ) {

		const g = new THREE.InstancedBufferGeometry();
		g.setAttribute( 'position', new THREE.Float32BufferAttribute( [ - 1, 0, 0, 1, 0, 0, 1, 1, 0, - 1, 1, 0 ], 3 ) );
		g.setIndex( [ 0, 1, 2, 0, 2, 3 ] );
		const seed = new Float32Array( DROPS * 4 );
		for ( let i = 0; i < DROPS; i ++ ) {

			seed[ i * 4 ] = rnd(); seed[ i * 4 + 1 ] = rnd(); seed[ i * 4 + 2 ] = rnd();
			// near / far: every third drop is in the near box (the far one is 50 times its volume: most drops there are
			// a pixel and only glitter in the lamp cones); the fraction carries the drop's own speed
			seed[ i * 4 + 3 ] = ( i % 3 === 0 ? 1 : 0 ) + rnd() * 0.999;

		}

		g.setAttribute( 'seed', new THREE.InstancedBufferAttribute( seed, 4 ) );
		g.instanceCount = 0;

		const sd = attribute( 'seed', 'vec4' );
		const isNear = floor( sd.w ), own = fract( sd.w );
		const S = mix( uFar, uNear, isNear );
		const spd = own.mul( 0.5 ).add( 0.75 );
		const p0 = sd.xyz.mul( S ).add( uDrift.mul( spd ) );
		// (the box stands a little above the eye: what falls past the face is the rain one sees)
		const rel = p0.sub( cameraPosition ).add( S.mul( vec3( 0.5, 0.35, 0.5 ) ) );
		const loc = rel.sub( S.mul( floor( rel.div( S ) ) ) ).sub( S.mul( vec3( 0.5, 0.35, 0.5 ) ) );
		const vel = uVel.mul( spd );
		const dir = normalize( vel );
		const len = length( vel ).mul( uShutter );
		const head = cameraPosition.add( loc );
		const dist = max( length( loc ), 0.05 );
		const view = loc.div( dist );
		const side = normalize( cross( dir, view ) );
		const px = dist.mul( uPx ); // one pixel there, in metres
		const core = max( uThin, px.mul( 1.6 ) ); // the visible width (at least a pixel and a half: a slanted line under that breaks into dots)
		const half = core.mul( 0.5 ).add( px.mul( 1.5 ) ); // the quad: a pixel and a half more each side (TRAA's neighbourhood)
		// fades: very near (no streak inside the camera), the edges of its box, the far end of the far box
		const e = abs( loc ).div( S.mul( 0.5 ) );
		const edge = float( 1 ).sub( smoothstep( 0.7, 1.0, max( e.x, e.z ) ) ).mul( float( 1 ).sub( smoothstep( 0.75, 1.0, e.y ) ) );
		const fade = smoothstep( 0.5, 3.2, dist ).mul( edge ).mul( select( isNear.greaterThan( 0.5 ), float( 1 ), smoothstep( 3.5, 7, dist ) ) );
		const lit = lampLight( head, view ).mul( uRainK ).add( uAmb );
		const col = lit.mul( fade ).mul( uThin.div( core ).mul( 2 ) ).mul( uRainOn );
		// a drop that would not show is not drawn: between the lamps, behind the camera, faded out
		const show = dot( col, vec3( 0.3, 0.6, 0.1 ) ).greaterThan( 0.0004 ).and( dot( loc, uFwd ).greaterThan( - 0.6 ) ).and( underCover( head ).lessThan( 0.5 ) );
		const corner = attribute( 'position', 'vec3' );
		const p = head.sub( dir.mul( len.mul( float( 1 ).sub( corner.y ) ) ) ).add( side.mul( corner.x.mul( half ) ) );
		const m = new THREE.MeshBasicNodeMaterial();
		additive( m );
		m.positionNode = select( show, p, vec3( 0, - 1e5, 0 ) );
		const vX = varying( corner.x.mul( half ).div( core.mul( 0.5 ) ) ), vY = varying( corner.y ), vC = varying( col );
		// across: a soft core a pixel or so wide; along: brightest at the head, a taper to the tail
		const prof = saturate( float( 1 ).sub( abs( vX ) ) );
		const along = smoothstep( 0.0, 0.55, vY ).mul( smoothstep( 1.0, 0.9, vY ) );
		m.colorNode = vec4( vC.mul( prof.mul( along ) ).mul( fogKeep() ), 1 );
		fresh( m );
		rain = add( new THREE.Mesh( g, m ), 20 );

	}

	// ================================================================== splashes, rings and drips (CPU spawned)
	// Each instance: A ( x, y, z, birth ), B ( r, g, b, fall ): a ring and a little crown where a drop lands; a drip
	// from an awning edge is the same with a fall time ( > 0 ): a short streak dropping from ( x, y, z ) to the ground
	// first. The light is taken once, where it lands (L.lightAt).
	const SPL = Math.max( 0, L.budget.splashes | 0 ), DRIPS = tier === 'phone' ? 16 : tier === 'low' ? 24 : 40;
	const NS = SPL + DRIPS;
	const sA = new Float32Array( NS * 4 ), sB = new Float32Array( NS * 4 ), sC = new Float32Array( NS * 4 ); // C: ( ground y, size, 0, 0 )
	for ( let i = 0; i < NS; i ++ ) sA[ i * 4 + 3 ] = - 1e3;
	const LIFE = 0.42;
	const uRingK = uniform( 0.25 ), uCrownK = uniform( 0.12 );
	let splash = null, aA = null, aB = null, aC = null;
	if ( NS > 0 ) {

		const g = new THREE.InstancedBufferGeometry();
		// quad 0: the ring, flat on the ground; quad 1: the crown / the falling drip, standing towards the camera
		g.setAttribute( 'position', new THREE.Float32BufferAttribute( [ - 1, - 1, 0, 1, - 1, 0, 1, 1, 0, - 1, 1, 0, - 1, 0, 1, 1, 0, 1, 1, 1, 1, - 1, 1, 1 ], 3 ) );
		g.setIndex( [ 0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7 ] );
		g.setAttribute( 'iA', aA = new THREE.InstancedBufferAttribute( sA, 4 ).setUsage( THREE.DynamicDrawUsage ) );
		g.setAttribute( 'iB', aB = new THREE.InstancedBufferAttribute( sB, 4 ).setUsage( THREE.DynamicDrawUsage ) );
		g.setAttribute( 'iC', aC = new THREE.InstancedBufferAttribute( sC, 4 ).setUsage( THREE.DynamicDrawUsage ) );
		g.instanceCount = 0;
		const A = attribute( 'iA', 'vec4' ), B = attribute( 'iB', 'vec4' ), C = attribute( 'iC', 'vec4' );
		const q = attribute( 'position', 'vec3' ), isCrown = q.z;
		const fall = B.w, age = uT.sub( A.w ), landed = age.sub( fall ), k = saturate( landed.div( LIFE ) );
		const size = C.y;
		const ground = vec3( A.x, C.x.add( 0.025 ), A.z );
		const toCam = cameraPosition.sub( ground );
		const dist = max( length( toCam ), 0.1 );
		const px = dist.mul( uPx );
		// the ring: from a drop's width to `size`, a line a pixel or 4 mm wide
		const rad = mix( 0.012, size, sqrt1( k ) );
		const ringW = max( 0.005, px.mul( 1.3 ) );
		const ringQ = rad.add( ringW.mul( 2 ) );
		const pRing = ground.add( vec3( q.x, 0, q.y ).mul( ringQ ) );
		// standing quad: the crown just after landing (4 cm, under 0.1 s), or the drip on its way down
		const sideV = normalize( cross( vec3( 0, 1, 0 ), toCam ) );
		const fallT = saturate( age.div( max( fall, 1e-3 ) ) );
		const yDrop = mix( A.y, C.x, fallT.mul( fallT ) );
		const falling = fall.greaterThan( 0 ).and( landed.lessThan( 0 ) );
		// (a falling drip: a thin streak as long as it falls in a 25th of a second, a pixel and a half wide)
		const dripW = max( float( 0.0025 ), px.mul( 1.5 ) );
		const dripH = age.mul( 9.81 * 0.04 ).add( 0.03 );
		const crownH = select( falling, dripH, float( 0.05 ) );
		const crownW = select( falling, dripW, max( float( 0.02 ), px.mul( 2.5 ) ) );
		const base = select( falling, vec3( A.x, yDrop, A.z ), ground );
		const pCrown = base.add( sideV.mul( q.x.mul( crownW ) ) ).add( vec3( 0, q.y.mul( crownH ), 0 ) );
		const live = select( isCrown.greaterThan( 0.5 ), falling.or( landed.greaterThan( 0 ).and( landed.lessThan( 0.09 ) ) ), landed.greaterThan( 0 ).and( k.lessThan( 1 ) ) );
		const m = new THREE.MeshBasicNodeMaterial();
		additive( m );
		m.positionNode = select( live, select( isCrown.greaterThan( 0.5 ), pCrown, pRing ), vec3( 0, - 1e5, 0 ) );
		const vQ = varying( q.xy ), vK = varying( k ), vW = varying( ringW.div( ringQ ) ), vR = varying( rad.div( ringQ ) );
		const vCrown = varying( isCrown ), vFall = varying( select( falling, float( 0.0025 ).div( dripW ).mul( smoothstep( 0.0, 0.12, age ) ), float( 0 ) ) ), vE = varying( float( 0.004 ).div( ringW ) );
		const vL = varying( B.xyz.mul( smoothstep( 22, 12, dist ) ) );
		const r = length( vQ );
		const ring = exp( r.sub( vR ).div( vW ).pow( 2 ).negate() ).mul( float( 1 ).sub( vK ).pow( 2 ) ).mul( vE ).mul( uRingK );
		// crown: a soft upright blob that rises and goes; the drip a thin bright line
		const cx = abs( vQ.x );
		const crown = saturate( float( 1 ).sub( cx ) ).mul( smoothstep( 0, 0.3, vQ.y ) ).mul( smoothstep( 1, 0.5, vQ.y ) ).mul( select( vFall.greaterThan( 0 ), vFall.mul( uCrownK ).mul( 2 ), uCrownK ) );
		m.colorNode = vec4( vL.mul( mix( ring, crown, vCrown ) ).mul( fogKeep() ), 1 );
		fresh( m );
		splash = add( new THREE.Mesh( g, m ), 21 );

	}

	// ================================================================== moths round the lamp heads
	const MOTHS = Math.max( 0, L.budget.moths | 0 );
	const MP = uniformArray( Array.from( { length: NM }, () => new THREE.Vector4( 0, - 1e4, 0, 0 ) ), 'vec4' );
	const MC = uniformArray( Array.from( { length: NM }, () => new THREE.Vector4() ), 'vec4' );
	const uMothOn = uniform( 0 ), uMothK = uniform( 0.06 );
	// lamp heads: the bright lanterns at lamp-post height (L.lights: windows and wall lamps are dimmer or higher)
	const heads = [];
	for ( let i = 0; i < lights.length; i ++ ) { const l = lights[ i ]; if ( l[ 1 ] > 2.4 && l[ 1 ] < 7.5 && lum[ i ] > 3 ) heads.push( i ); }
	const slot = new Int32Array( NM ).fill( - 1 );
	let moths = null, mothN = 0;
	if ( MOTHS > 0 && heads.length && ! reduce ) {

		const n = Math.min( MOTHS, NM * 6 );
		const g = new THREE.InstancedBufferGeometry();
		g.setAttribute( 'position', new THREE.Float32BufferAttribute( [ - 1, - 1, 0, 1, - 1, 0, 1, 1, 0, - 1, 1, 0 ], 3 ) );
		g.setIndex( [ 0, 1, 2, 0, 2, 3 ] );
		const ms = new Float32Array( n * 4 );
		for ( let i = 0; i < n; i ++ ) { ms[ i * 4 ] = i % NM; ms[ i * 4 + 1 ] = rnd(); ms[ i * 4 + 2 ] = rnd(); ms[ i * 4 + 3 ] = rnd(); }
		g.setAttribute( 'mseed', new THREE.InstancedBufferAttribute( ms, 4 ) );
		g.instanceCount = mothN = n;
		const s = attribute( 'mseed', 'vec4' );
		const hp = MP.element( s.x.toInt() ), hc = MC.element( s.x.toInt() );
		const t = uT;
		const dirn = select( s.y.greaterThan( 0.5 ), float( 1 ), float( - 1 ) );
		const ang = t.mul( s.z.mul( 3 ).add( 2.2 ) ).mul( dirn ).add( s.y.mul( TAU * 3 ) ).add( sin( t.mul( 2.3 ).add( s.w.mul( 17 ) ) ).mul( 0.8 ) );
		const rad = s.w.mul( 0.5 ).add( 0.3 ).add( sin( t.mul( 5.1 ).add( s.y.mul( 23 ) ) ).mul( 0.06 ) );
		const hgt = sin( t.mul( s.y.add( 1.1 ) ).add( s.w.mul( 9 ) ) ).mul( 0.3 ).add( sin( t.mul( 6.7 ).add( s.z.mul( 31 ) ) ).mul( 0.04 ) ).sub( 0.02 );
		const off = vec3( cos( ang ).mul( rad ), hgt, sin( ang ).mul( rad ) );
		const c = hp.xyz.add( off );
		const toCam = cameraPosition.sub( c );
		const dist = max( length( toCam ), 0.1 );
		const px = dist.mul( uPx );
		const core = max( float( 0.012 ), px.mul( 0.8 ) );
		const half = core.add( px.mul( 1.5 ) );
		const right = normalize( cross( vec3( 0, 1, 0 ), toCam ) ), up = normalize( cross( toCam, right ) );
		const q = attribute( 'position', 'vec3' );
		const d2 = max( dot( off, off ), 0.03 );
		// wings: a beat far above the frame rate, seen as a flicker
		const beat = sin( t.mul( 41 ).add( s.z.mul( 50 ) ) ).mul( 0.4 ).add( 0.6 );
		const col = hc.rgb.mul( uMothK ).div( d2 ).mul( beat ).mul( float( 0.012 ).div( core ) ).mul( hp.w ).mul( uMothOn ).mul( smoothstep( 40, 18, dist ) );
		const show = hp.w.greaterThan( 0.01 ).and( uMothOn.greaterThan( 0.001 ) );
		const m = new THREE.MeshBasicNodeMaterial();
		additive( m );
		m.positionNode = select( show, c.add( right.mul( q.x.mul( half ) ) ).add( up.mul( q.y.mul( half ) ) ), vec3( 0, - 1e5, 0 ) );
		const vQ = varying( q.xy.mul( half ).div( core ) ), vC = varying( col );
		const r = length( vQ );
		m.colorNode = vec4( vC.mul( saturate( float( 1 ).sub( r ) ).pow( 2 ) ).mul( fogKeep() ), 1 );
		fresh( m );
		moths = add( new THREE.Mesh( g, m ), 22 );

	}

	// ================================================================== bats round the tower
	const tw = L.city.spots && L.city.spots.tower && L.city.spots.tower[ 0 ];
	const BATS = Math.max( 0, L.budget.birds | 0 );
	const uBatOn = uniform( 0 );
	let bats = null;
	if ( tw && BATS > 0 && ! reduce ) {

		const TH = tw.height || 32;
		const ctr = L.toWorld( tw.pos[ 0 ], tw.pos[ 1 ], tw.pos[ 2 ] || 0 );
		const g = new THREE.InstancedBufferGeometry();
		// two wings: ( along the body, out to the side, 0 / 1 tip ) - triangles hinged on the body
		g.setAttribute( 'position', new THREE.Float32BufferAttribute( [ 1, 0, 0, - 1, 0, 0, 0.1, - 1, 1, 1, 0, 0, - 1, 0, 0, 0.1, 1, 1 ], 3 ) );
		const bs = new Float32Array( BATS * 4 );
		for ( let i = 0; i < BATS; i ++ ) { bs[ i * 4 ] = rnd(); bs[ i * 4 + 1 ] = rnd(); bs[ i * 4 + 2 ] = rnd(); bs[ i * 4 + 3 ] = rnd(); }
		g.setAttribute( 'bseed', new THREE.InstancedBufferAttribute( bs, 4 ) );
		g.instanceCount = BATS;
		const s = attribute( 'bseed', 'vec4' ), t = uT;
		const dirn = select( s.x.greaterThan( 0.5 ), float( 1 ), float( - 1 ) );
		const w = s.y.mul( 0.25 ).add( 0.22 ).mul( dirn );
		// a loop round the tower that breathes in and out and up and down, with the jinks of a bat
		const th = t.mul( w ).add( s.z.mul( TAU ) ).add( sin( t.mul( 1.7 ).add( s.w.mul( 11 ) ) ).mul( 0.25 ) );
		const R = s.w.mul( 10 ).add( 9 ).add( sin( t.mul( 0.31 ).add( s.y.mul( 7 ) ) ).mul( 4 ) );
		const hy = float( ctr.y + TH * 0.62 ).add( s.z.mul( TH * 0.45 ) ).add( sin( t.mul( 0.6 ).add( s.x.mul( 9 ) ) ).mul( 3 ) ).add( sin( t.mul( 3.3 ).add( s.y.mul( 13 ) ) ).mul( 0.5 ) );
		const c = vec3( float( ctr.x ).add( cos( th ).mul( R ) ), hy, float( ctr.z ).add( sin( th ).mul( R ) ) );
		const fwd = normalize( vec3( sin( th ).negate().mul( dirn ), cos( t.mul( 3.3 ).add( s.y.mul( 13 ) ) ).mul( 0.3 ), cos( th ).mul( dirn ) ) );
		const rgt = normalize( cross( fwd, vec3( 0, 1, 0 ) ) );
		const q = attribute( 'position', 'vec3' );
		const flap = sin( t.mul( s.x.mul( 4 ).add( 11 ) ).add( s.w.mul( 40 ) ) );
		const span = float( 0.2 );
		const p = c.add( fwd.mul( q.x.mul( 0.06 ) ) ).add( rgt.mul( q.y.mul( span ) ) ).add( vec3( 0, q.z.mul( flap ).mul( 0.13 ), 0 ) );
		const m = new THREE.MeshBasicNodeMaterial();
		m.side = THREE.DoubleSide; m.toneMapped = false; m.fog = false;
		m.positionNode = select( uBatOn.greaterThan( 0.01 ), p, vec3( 0, - 1e5, 0 ) );
		// a silhouette: darker than the sky behind it, in the same fog as the town
		m.colorNode = mix( vec3( 0.0012, 0.0014, 0.002 ), eng.FOG.color, eng.fogAmount ? eng.fogAmount() : float( 0 ) );
		fresh( m );
		bats = add( new THREE.Mesh( g, m ), 0 );

	}

	// ================================================================== leaves carried along the ground in gusts
	const LEAVES = reduce ? 0 : tier === 'phone' ? 10 : tier === 'low' ? 16 : 28;
	const trees = ( L.city.spots && L.city.spots.tree ) || [];
	let leaves = null;
	const leaf = [];
	if ( LEAVES > 0 && trees.length ) {

		const g = new THREE.PlaneGeometry( 0.09, 0.06 );
		const m = new THREE.MeshBasicNodeMaterial();
		m.side = THREE.DoubleSide; m.toneMapped = false; m.fog = false;
		fresh( m );
		const im = new THREE.InstancedMesh( g, m, LEAVES );
		im.instanceMatrix.setUsage( THREE.DynamicDrawUsage );
		im.instanceColor = new THREE.InstancedBufferAttribute( new Float32Array( LEAVES * 3 ), 3 ).setUsage( THREE.DynamicDrawUsage );
		im.count = 0;
		for ( let i = 0; i < LEAVES; i ++ ) leaf.push( { on: false, x: 0, y: 0, z: 0, g: 0, vx: 0, vy: 0, vz: 0, rx: 0, ry: 0, rz: 0, wx: 0, wy: 0, wz: 0, age: 0, life: 0, tint: rnd() } );
		leaves = add( im, 0 );

	}

	// ================================================================== the air and the sky
	const SU = eng.sky && eng.sky.userData && eng.sky.userData.U;
	const FOG = eng.FOG, NB = eng.NB, P = eng.P;
	const base = {
		fogDensity: FOG.density.value, fogMist: FOG.mist.value, fogColor: FOG.color.value.clone(),
		nbFog: NB ? NB.fog.value : 0, nbMist: NB ? NB.mist.value : 0, nbMax: NB ? NB.max.value : 0,
		ssr: P.ssr.value, lift: P.lift.value, tint: P.tint.value.clone(),
		bloom: eng.nbPass ? eng.nbPass.intensity.value : null,
		sky: SU ? { cover: SU.cover.value, cloudGain: SU.cloudGain.value, glowGain: SU.glowGain.value, stars: SU.stars.value, moon: SU.moon.value, gain: SU.gain.value, clouds: SU.clouds.value, cloud: SU.cloud.value.clone(), zenith: SU.zenith.value.clone(), horizon: SU.horizon.value.clone() } : null,
	};
	const tmpC = new THREE.Color();
	let flash = 0;
	const air = ( dt ) => {

		const rain = W.rain, mist = W.mist;
		// the haze (squared in the exponent, the far side of the square) and the ground mist (from the first metre on)
		FOG.density.value = base.fogDensity * ( 1 + 0.45 * rain + 0.35 * mist );
		FOG.mist.value = base.fogMist + 0.014 * mist + 0.0025 * rain;
		if ( NB ) {

			// the scattered share: a lamp down the street smears into the air around it, more so in mist
			NB.fog.value = base.nbFog * ( 1 + 0.6 * rain + 0.9 * mist );
			NB.mist.value = base.nbMist + 0.05 * mist + 0.006 * rain;
			if ( eng.nbPass && base.bloom !== null ) eng.nbPass.intensity.value = base.bloom * ( 1 + 0.45 * mist + 0.15 * rain );

		}

		// mist lifts the fog colour a little towards the lamps' warmth (lit air), never to grey
		FOG.color.value.copy( base.fogColor ).lerp( tmpC.setRGB( base.fogColor.r * 1.9 + 0.006, base.fogColor.g * 1.5 + 0.004, base.fogColor.b * 1.05 ), mist * 0.45 );
		// dry paving mirrors less
		P.ssr.value = base.ssr * ( 0.55 + 0.45 * W.wet );
		// lightning: an envelope with a short rise, so the sky lights and fades and never strobes
		const target = reduce ? 0 : W.flash;
		flash += ( target - flash ) * ( 1 - Math.exp( - dt * ( target > flash ? 22 : 6 ) ) );
		const f = flash * flash * ( 3 - 2 * flash );
		if ( SU ) {

			const b = base.sky, wet = Math.max( rain, 0.7 * mist );
			SU.cover.value = b.cover - 0.12 * rain - 0.06 * mist;
			SU.stars.value = b.stars * ( 1 - 0.92 * Math.min( 1, rain * 1.4 + mist ) );
			SU.moon.value = b.moon * ( 1 - 0.8 * Math.min( 1, rain * 1.2 + 0.5 * mist ) );
			SU.cloudGain.value = b.cloudGain * ( 1 - 0.15 * rain ) * ( 1 + 3 * f );
			SU.glowGain.value = b.glowGain * ( 1 + 0.25 * wet ) * ( 1 + 0.3 * f );
			SU.cloud.value.copy( b.cloud ).lerp( tmpC.setRGB( 0.07, 0.095, 0.17 ), f * 0.7 );
			SU.zenith.value.copy( b.zenith ).lerp( tmpC.setRGB( 0.03, 0.04, 0.07 ), f * 0.5 );
			SU.horizon.value.copy( b.horizon ).lerp( tmpC.setRGB( 0.06, 0.075, 0.13 ), f * 0.5 );

		}

		// the whole picture: a small cool lift while the sky is lit (the town cannot be relit: it is baked)
		P.lift.value = base.lift + 0.0035 * f;
		P.tint.value.copy( base.tint ).multiply( tmpC.setRGB( 1 - 0.03 * f, 1 + 0.01 * f, 1 + 0.09 * f ) );

	};

	// ================================================================== per frame
	const fwd = new THREE.Vector3(), cam = new THREE.Vector3(), bufSize = new THREE.Vector2(), lt = {};
	const drift = uDrift.value;
	let spawnI = 0, dripClock = 0, moTimer = 0, gustWas = 0;

	const spawnSplash = ( i, t ) => {

		// somewhere on the ground in front of the camera, more of them near
		const yaw = Math.atan2( fwd.x, - fwd.z ); // three: x east, -z north
		const a = yaw + ( rnd() - 0.5 ) * ( rnd() < 0.8 ? 2.2 : 6.2 );
		const r = 0.8 + 13 * Math.pow( rnd(), 1.6 );
		const tx = cam.x + Math.sin( a ) * r, ty = - cam.z + Math.cos( a ) * r; // town frame
		const gz = L.nav ? L.nav.groundAt( tx, ty, L.player.z + 0.15 ) ?? L.nav.groundAt( tx, ty, L.player.z + 0.6 ) : null;
		if ( gz === null || gz === undefined || Math.abs( gz - L.player.z ) > 1.5 || covered( tx, ty, gz + 0.5 ) ) { sA[ i * 4 + 3 ] = t - LIFE * 0.5; sA[ i * 4 + 1 ] = - 1e4; sC[ i * 4 ] = - 1e4; return false; } // (try again in a moment, out of sight meanwhile)
		L.lightAt( tx, ty, gz + 0.1, lt );
		// (a slot that was idle starts at a random point of its life, or they would all land in step)
		const idle = t - sA[ i * 4 + 3 ] > LIFE + 0.5;
		sA[ i * 4 ] = tx; sA[ i * 4 + 1 ] = gz; sA[ i * 4 + 2 ] = - ty; sA[ i * 4 + 3 ] = idle ? t - rnd() * LIFE : t;
		sB[ i * 4 ] = lt.r + 0.02; sB[ i * 4 + 1 ] = lt.g + 0.025; sB[ i * 4 + 2 ] = lt.b + 0.04; sB[ i * 4 + 3 ] = 0; // (+ a cool sky share)
		sC[ i * 4 ] = gz; sC[ i * 4 + 1 ] = 0.05 + 0.05 * rnd() * ( 0.5 + W.rain );
		return true;

	};

	const awnings = ( L.city.spots && L.city.spots.awning ) || [];
	const spawnDrip = ( i, t ) => {

		// a drop off the front edge of an awning near the camera (it has been raining: they go on dripping a while)
		let best = null, seen = 0;
		for ( const a of awnings ) {

			const dx = a.pos[ 0 ] - cam.x, dy = a.pos[ 1 ] + cam.z;
			if ( dx * dx + dy * dy < 30 * 30 && rnd() * ++ seen < 1 ) best = a; // (one of those near, at random)

		}

		if ( ! best ) { sA[ i * 4 + 3 ] = t + 1 + rnd() * 2; sB[ i * 4 + 3 ] = 0.001; return; }
		const fx = best.face[ 0 ], fy = best.face[ 1 ], w = best.width || 3;
		const u = ( rnd() - 0.5 ) * w * 0.95;
		// the front edge: the awning reaches ~1 m out of the wall it hangs on, its valance ~0.8 m under where it is fixed
		const tx = best.pos[ 0 ] + fx * 1.0 - fy * u, ty = best.pos[ 1 ] + fy * 1.0 + fx * u, top = best.pos[ 2 ] - 0.8;
		const z0 = best.pos[ 2 ] - 2.6; // (an awning hangs some 2.75 m over the pavement)
		const gz = L.nav ? L.nav.groundAt( tx, ty, z0 ) ?? L.nav.groundAt( tx, ty, z0 + 0.5 ) : null;
		if ( gz === null || gz === undefined ) { sA[ i * 4 + 3 ] = t + 1; sB[ i * 4 + 3 ] = 0.001; return; }
		L.lightAt( tx, ty, top - 0.6, lt );
		const h = Math.max( 0.3, top - gz ), fall = Math.sqrt( 2 * h / 9.81 );
		sA[ i * 4 ] = tx; sA[ i * 4 + 1 ] = top; sA[ i * 4 + 2 ] = - ty; sA[ i * 4 + 3 ] = t + rnd() * 1.5 / ( 0.3 + W.wet );
		sB[ i * 4 ] = lt.r + 0.1; sB[ i * 4 + 1 ] = lt.g + 0.12; sB[ i * 4 + 2 ] = lt.b + 0.18; sB[ i * 4 + 3 ] = fall;
		sC[ i * 4 ] = gz; sC[ i * 4 + 1 ] = 0.07;

	};

	const pickHeads = () => {

		// the lamp heads nearest the camera; a head that is still near keeps its slot (its moths do not jump)
		const near = [];
		for ( const i of heads ) {

			const l = lights[ i ], d2 = ( l[ 0 ] - cam.x ) ** 2 + ( l[ 1 ] - cam.y ) ** 2 + ( l[ 2 ] - cam.z ) ** 2;
			if ( d2 < 45 * 45 ) near.push( [ d2, i ] );

		}

		near.sort( ( a, b ) => a[ 0 ] - b[ 0 ] );
		const keep = new Set( near.slice( 0, NM + 8 ).map( ( x ) => x[ 1 ] ) );
		for ( let k = 0; k < NM; k ++ ) if ( slot[ k ] >= 0 && ! keep.has( slot[ k ] ) ) slot[ k ] = - 1;
		const used = new Set( slot );
		let j = 0;
		for ( let k = 0; k < NM; k ++ ) {

			if ( slot[ k ] >= 0 ) continue;
			while ( j < near.length && used.has( near[ j ][ 1 ] ) ) j ++;
			if ( j < near.length ) { slot[ k ] = near[ j ][ 1 ]; used.add( slot[ k ] ); j ++; }

		}

		for ( let k = 0; k < NM; k ++ ) {

			const i = slot[ k ], P4 = MP.array[ k ], C4 = MC.array[ k ];
			if ( i < 0 ) { P4.set( 0, - 1e4, 0, 0 ); C4.set( 0, 0, 0, 0 ); continue; }
			const l = lights[ i ];
			// (some lamps have no moths tonight)
			P4.set( l[ 0 ], l[ 1 ] - 0.05, l[ 2 ], ( ( i * 2654435761 ) >>> 0 ) % 7 < 2 ? 0 : 1 );
			C4.set( l[ 3 ], l[ 4 ], l[ 5 ], 0 );

		}

	};

	const m4 = new THREE.Matrix4(), qn = new THREE.Quaternion(), eu = new THREE.Euler(), v3 = new THREE.Vector3(), sc = new THREE.Vector3();
	const stepLeaves = ( dt, t ) => {

		const wind = W.wind, gust = W.gust, wdx = W.windDir[ 0 ], wdy = W.windDir[ 1 ];
		// a gust lifts a few from under the trees near the camera
		const gusting = gust > Math.max( 0.08, W.wind * 0.75 ) && gust > gustWas;
		gustWas = gust;
		let n = 0;
		for ( const f of leaf ) {

			if ( ! f.on && gusting && rnd() < dt * ( 0.6 + 3 * gust ) && trees.length ) {

				// a tree within 30 m (try a few)
				for ( let k = 0; k < 6; k ++ ) {

					const tr = trees[ Math.floor( rnd() * trees.length ) ];
					const dx = tr.pos[ 0 ] - cam.x, dy = tr.pos[ 1 ] + cam.z;
					if ( dx * dx + dy * dy > 30 * 30 ) continue;
					const x = tr.pos[ 0 ] + ( rnd() - 0.5 ) * 4, y = tr.pos[ 1 ] + ( rnd() - 0.5 ) * 4;
					const gz = L.nav ? L.nav.groundAt( x, y, ( tr.pos[ 2 ] || 0 ) + 0.5 ) : null;
					if ( gz === null || gz === undefined ) continue;
					Object.assign( f, { on: true, x, y, g: gz, z: gz + 0.02 + rnd() * 0.4, vx: 0, vy: 0, vz: 0, age: 0, life: 5 + rnd() * 6, rx: rnd() * 6, ry: rnd() * 6, rz: rnd() * 6, wx: ( rnd() - 0.5 ) * 9, wy: ( rnd() - 0.5 ) * 9, wz: ( rnd() - 0.5 ) * 9 } );
					break;

				}

			}

			if ( ! f.on ) continue;
			f.age += dt;
			// pushed towards the wind's speed (on the ground: in hops), drag, a little lift with the gust, gravity
			const ws = ( 0.6 + 5.5 * gust ) * ( 0.7 + 0.3 * Math.sin( t * 3 + f.tint * 20 ) );
			const tvx = wdx * ws, tvy = wdy * ws;
			f.vx += ( tvx - f.vx ) * Math.min( 1, dt * 1.8 ); f.vy += ( tvy - f.vy ) * Math.min( 1, dt * 1.8 );
			// (a gust lifts it in short hops, never above a metre or so: they are carried along the ground)
			const h = f.z - f.g;
			f.vz += ( - 3.2 + gust * 5 * Math.max( 0, Math.sin( t * 2.1 + f.tint * 9 ) ) * Math.max( 0, 1 - h ) ) * dt;
			f.vz *= 1 - Math.min( 1, dt * 1.5 );
			const nx = f.x + f.vx * dt, ny = f.y + f.vy * dt;
			const moved = Math.abs( f.vx ) + Math.abs( f.vy ) > 0.03;
			const gz = ! moved ? f.g : L.nav ? L.nav.groundAt( nx, ny, f.g + 0.3 ) : null;
			if ( gz === null || gz === undefined ) { f.vx *= - 0.3; f.vy *= - 0.3; } else { f.x = nx; f.y = ny; f.g = gz; }
			f.z += f.vz * dt;
			const onGround = f.z <= f.g + 0.01;
			if ( onGround ) { f.z = f.g + 0.01; f.vz = Math.max( 0, f.vz ) * 0.2; f.vx *= 1 - Math.min( 1, dt * ( gust > 0.12 ? 1.5 : 5 ) ); f.vy *= 1 - Math.min( 1, dt * ( gust > 0.12 ? 1.5 : 5 ) ); }
			const sp = Math.hypot( f.vx, f.vy );
			f.rx += f.wx * dt * Math.min( 1, sp ); f.ry += f.wy * dt * Math.min( 1, sp ); f.rz += f.wz * dt * Math.min( 1, sp );
			if ( onGround && sp < 0.2 ) { f.rx = Math.PI / 2 * Math.sign( Math.sin( f.rx ) || 1 ); }
			const dc = Math.hypot( f.x - cam.x, f.y + cam.z );
			if ( f.age > f.life || dc > 45 ) { f.on = false; continue; }
			const s = Math.min( 1, f.age * 4, ( f.life - f.age ) * 1.5 ) * ( 0.8 + 0.5 * f.tint );
			eu.set( f.rx, f.ry, f.rz );
			qn.setFromEuler( eu );
			m4.compose( v3.set( f.x, f.z + 0.02, - f.y ), qn, sc.set( s, s, s ) );
			leaves.setMatrixAt( n, m4 );
			L.lightAt( f.x, f.y, f.z + 0.2, lt );
			// a dry brown leaf: albedo / pi of what arrives, and the night's cool fill
			const a = 0.06 + 0.04 * f.tint;
			leaves.instanceColor.setXYZ( n, a * 1.0 * lt.r + 0.004, a * 0.62 * lt.g + 0.0045, a * 0.3 * lt.b + 0.006 );
			n ++;

		}

		leaves.count = n;
		if ( n ) { leaves.instanceMatrix.needsUpdate = true; leaves.instanceColor.needsUpdate = true; }

	};

	// (tuning from the console: life.parts.weather.K)
	const K = { rain: 1, thin: 1 };
	let gone = false;
	const update = ( dt, t ) => {

		if ( gone ) return;

		uT.value = t;
		camera.getWorldPosition( cam );
		camera.getWorldDirection( fwd );
		renderer.getDrawingBufferSize( bufSize );
		uPx.value = 2 * Math.tan( THREE.MathUtils.degToRad( camera.fov ) / 2 ) / Math.max( 1, bufSize.y ) / ( camera.zoom || 1 );
		uFwd.value.copy( fwd );

		const R = W.rain;
		// --- rain: fall speed from a drizzle's 4 m/s to a downpour's 9, the wind's slant on top
		if ( rain ) {

			const n = Math.round( DROPS * Math.min( 1, Math.pow( Math.max( 0, R ), 1.35 ) * 1.05 ) );
			rain.geometry.instanceCount = R > 0.02 ? n : 0;
			if ( n > 0 ) {

				const fall = 4 + 5.5 * Math.min( 1, R );
				const ws = ( W.wind * 0.6 + W.gust * 0.9 ) * 7;
				uVel.value.set( W.windDir[ 0 ] * ws, - fall, - W.windDir[ 1 ] * ws );
				drift.addScaledVector( uVel.value, dt );
				if ( Math.abs( drift.y ) > 5e3 ) drift.set( 0, 0, 0 );
				// a drizzle: fine and short, a downpour: longer, a little thicker, brighter
				uShutter.value = 0.04;
				uThin.value = ( 0.0011 + 0.0008 * R ) * K.thin;
				uRainK.value = ( 0.28 + 0.2 * R ) * K.rain;
				uRainOn.value = Math.min( 1, R * 6 );
				pickLights( cam.x, cam.y, cam.z );

			}

		}

		// --- splashes (and the drips from the awnings, while it rains and a while after)
		if ( splash ) {

			const active = Math.round( SPL * Math.min( 1, R * 1.1 ) );
			for ( let i = 0; i < active; i ++ ) if ( t - sA[ i * 4 + 3 ] > LIFE + 0.02 ) spawnSplash( i, t );
			for ( let i = active; i < SPL; i ++ ) if ( sA[ i * 4 + 3 ] > t - LIFE - 1 ) sA[ i * 4 + 3 ] = - 1e3; // (let the last ones finish)
			const dripOn = W.wet > 0.6 || R > 0.1;
			for ( let i = SPL; i < NS; i ++ ) {

				const a = sA[ i * 4 + 3 ], fall = sB[ i * 4 + 3 ];
				if ( ! dripOn ) { if ( fall > 0.01 && t - a > fall + LIFE ) sA[ i * 4 + 3 ] = - 1e3; continue; }
				if ( fall <= 0.01 ) { if ( t > a ) spawnDrip( i, t ); continue; }
				if ( t - a > fall + LIFE + 0.05 ) spawnDrip( i, t );

			}

			splash.geometry.instanceCount = NS;
			aA.needsUpdate = true; aB.needsUpdate = true; aC.needsUpdate = true;

		}

		// --- moths: out in the dry, gone in the rain
		if ( moths ) {

			const want = Math.max( 0, 1 - R * 6 ) * ( 1 - 0.4 * W.wind );
			uMothOn.value += ( want - uMothOn.value ) * Math.min( 1, dt * 0.5 );
			if ( ( moTimer -= dt ) <= 0 ) { moTimer = 0.5; pickHeads(); }
			moths.geometry.instanceCount = uMothOn.value > 0.005 ? mothN : 0;

		}

		// --- bats in clear air
		if ( bats ) {

			const want = Math.max( 0, 1 - R * 5 - W.mist * 1.2 - W.storm );
			uBatOn.value += ( want - uBatOn.value ) * Math.min( 1, dt * 0.3 );
			bats.geometry.instanceCount = Math.round( BATS * Math.min( 1, uBatOn.value * 1.2 ) );

		}

		if ( leaves ) stepLeaves( dt, t );
		air( dt );

	};

	update( 0, L.time || 0 );

	return {
		update, K,
		// (for checking from the console)
		debug: { sA, sB, sC, uRainK, uRingK, uCrownK, uMothK, uPhase, uAmb, uThin, LP, LC, MP },
		dispose() {

			gone = true;
			for ( const o of objects ) eng.scene.remove( o );
			for ( const m of materials ) m.dispose();
			for ( const g of geometries ) g.dispose();
			camera.layers.disable( LAYER );
			// the look as it was
			FOG.density.value = base.fogDensity; FOG.mist.value = base.fogMist; FOG.color.value.copy( base.fogColor );
			if ( NB ) { NB.fog.value = base.nbFog; NB.mist.value = base.nbMist; }
			if ( eng.nbPass && base.bloom !== null ) eng.nbPass.intensity.value = base.bloom;
			P.ssr.value = base.ssr; P.lift.value = base.lift; P.tint.value.copy( base.tint );
			if ( SU ) { const b = base.sky; SU.cover.value = b.cover; SU.cloudGain.value = b.cloudGain; SU.glowGain.value = b.glowGain; SU.stars.value = b.stars; SU.moon.value = b.moon; SU.cloud.value.copy( b.cloud ); SU.zenith.value.copy( b.zenith ); SU.horizon.value.copy( b.horizon ); }

		},
	};

}

// (a ring grows fast and slows: the square root of its age)
function sqrt1( k ) { return k.sqrt(); }

function mulberry( a ) {

	return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul( a ^ a >>> 15, 1 | a ); t = t + Math.imul( t ^ t >>> 7, 61 | t ) ^ t; return ( ( t ^ t >>> 14 ) >>> 0 ) / 4294967296; };

}
