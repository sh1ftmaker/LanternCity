// The townsfolk: carved, faceted figures in period clothes who walk the pavements, look into shop windows, sit on the
// benches and at the cafe in dry weather, stand in twos and threes under the plaza lamps, open umbrellas when it
// rains, shelter under awnings, go home in a storm and come back out when it clears; a lamplighter does his round of
// the ring, a watchman paces the lane inside the wall, and someone always stands at the gates.
//
// Bodies and their shading: life_people_mesh.js (one instanced draw for all of them, one for their contact shadows).
// Here: the walking graph (the pavements of city.json's streets, the plaza, the wall lane, checked against the nav
// regions and colliders), the places people go to, and a small state machine per person.
//
// ?people=N (life.js) sets how many. Exports what the sound part reads: count, positions (town x, y pairs of the
// people out), densityAt( x, y, r ) (people per 100 m2).

import { createFigures, STRIDE, OFF, PART, WOOL, J, trianglesOf } from './life_people_mesh.js';

const CLS_W = { plaza: 3.2, avenue: 3.0, boulevard: 2.4, ring: 0.8, street: 0.6, lane: 0.04, wall: 0.015, gate: 0.15, out: 0 };
const TAU = Math.PI * 2;
const wrap = ( a ) => { a = ( a + Math.PI ) % TAU; if ( a < 0 ) a += TAU; return a - Math.PI; };
const clamp = ( x, a, b ) => x < a ? a : x > b ? b : x;
const smooth = ( a, b, x ) => { const t = clamp( ( x - a ) / ( b - a ), 0, 1 ); return t * t * ( 3 - 2 * t ); };
// yaw: the three.js convention of the mesh: forward in the town frame is ( sin yaw, - cos yaw )
const yawOf = ( dx, dy ) => Math.atan2( dx, - dy );

function rng( seed ) {

	let a = seed >>> 0;
	const f = () => { a = ( a + 0x6D2B79F5 ) >>> 0; let t = a; t = Math.imul( t ^ ( t >>> 15 ), t | 1 ); t ^= t + Math.imul( t ^ ( t >>> 7 ), t | 61 ); return ( ( t ^ ( t >>> 14 ) ) >>> 0 ) / 4294967296; };
	f.pick = ( arr ) => arr[ Math.floor( f() * arr.length ) ];
	f.range = ( a, b ) => a + ( b - a ) * f();
	return f;

}

// ---------------------------------------------------------------------------------------------- the ground
function buildGround( nav ) {

	// the nav regions and the colliders in 4 m cells (nav.groundAt scans all 2000+ regions per call)
	const G = 4, regs = new Map(), cols = new Map();
	const add = ( map, x0, y0, x1, y1, v ) => {

		for ( let cx = Math.floor( x0 / G ); cx <= Math.floor( x1 / G ); cx ++ ) for ( let cy = Math.floor( y0 / G ); cy <= Math.floor( y1 / G ); cy ++ ) {

			const k = cx * 4096 + cy;
			( map.get( k ) || map.set( k, [] ).get( k ) ).push( v );

		}

	};

	for ( const r of nav.regions ) add( regs, r.rect[ 0 ], r.rect[ 1 ], r.rect[ 2 ], r.rect[ 3 ], r );
	for ( const c of nav.colliders ) {

		const zr = c.z;
		if ( zr && ( zr[ 1 ] < 0.25 || zr[ 0 ] > 1.6 ) ) continue; // (kerbs; signs and awnings overhead)
		if ( c.t === 'c' ) add( cols, c.c[ 0 ] - c.rad, c.c[ 1 ] - c.rad, c.c[ 0 ] + c.rad, c.c[ 1 ] + c.rad, c );
		else {

			const ex = Math.abs( c.h[ 0 ] * c.cos ) + Math.abs( c.h[ 1 ] * c.sin ), ey = Math.abs( c.h[ 0 ] * c.sin ) + Math.abs( c.h[ 1 ] * c.cos );
			add( cols, c.c[ 0 ] - ex, c.c[ 1 ] - ey, c.c[ 0 ] + ex, c.c[ 1 ] + ey, c );

		}

	}

	const cell = ( map, x, y ) => map.get( Math.floor( x / G ) * 4096 + Math.floor( y / G ) );
	// as nav.groundAt
	const height = ( x, y, z = 0.15 ) => {

		const list = cell( regs, x, y );
		if ( ! list ) return null;
		let best = null;
		for ( const r of list ) {

			const R = r.rect;
			if ( x < R[ 0 ] || x > R[ 2 ] || y < R[ 1 ] || y > R[ 3 ] ) continue;
			const h = nav.heightOf( r, x, y );
			if ( h <= z + nav.step ) { if ( best === null || h > best ) best = h; } else if ( h < z + nav.head ) return null;

		}

		if ( best !== null && best < z - nav.drop ) return null;
		return best;

	};
	// how far inside a collider (x, y) with a body of radius r is (0: clear), and the way out
	const out = { x: 0, y: 0 };
	const push = ( x, y, rad ) => {

		const list = cell( cols, x, y );
		out.x = x; out.y = y;
		if ( ! list ) return false;
		let hit = false;
		for ( const c of list ) {

			if ( c.t === 'c' ) {

				const dx = out.x - c.c[ 0 ], dy = out.y - c.c[ 1 ], R = c.rad + rad, d2 = dx * dx + dy * dy;
				if ( d2 >= R * R ) continue;
				const d = Math.sqrt( d2 ) || 1e-6;
				out.x = c.c[ 0 ] + dx / d * R; out.y = c.c[ 1 ] + dy / d * R; hit = true;

			} else {

				const dx = out.x - c.c[ 0 ], dy = out.y - c.c[ 1 ];
				const lx = dx * c.cos + dy * c.sin, ly = - dx * c.sin + dy * c.cos, hx = c.h[ 0 ], hy = c.h[ 1 ];
				const qx = clamp( lx, - hx, hx ), qy = clamp( ly, - hy, hy ), ex = lx - qx, ey = ly - qy, d2 = ex * ex + ey * ey;
				if ( d2 >= rad * rad ) continue;
				let nx, ny;
				if ( d2 > 1e-10 ) { const d = Math.sqrt( d2 ); nx = qx + ex / d * rad; ny = qy + ey / d * rad; } else if ( hx - Math.abs( lx ) < hy - Math.abs( ly ) ) { nx = Math.sign( lx || 1 ) * ( hx + rad ); ny = ly; } else { nx = lx; ny = Math.sign( ly || 1 ) * ( hy + rad ); }
				out.x = c.c[ 0 ] + nx * c.cos - ny * c.sin; out.y = c.c[ 1 ] + nx * c.sin + ny * c.cos; hit = true;

			}

		}

		return hit;

	};
	const blocked = ( x, y, rad = 0.3 ) => push( x, y, rad );
	const walkable = ( x, y, rad = 0.3 ) => height( x, y ) !== null && ! blocked( x, y, rad );
	const clearLine = ( x0, y0, x1, y1, rad = 0.3 ) => {

		const d = Math.hypot( x1 - x0, y1 - y0 ), n = Math.max( 1, Math.ceil( d / 0.35 ) );
		for ( let i = 0; i <= n; i ++ ) if ( ! walkable( x0 + ( x1 - x0 ) * i / n, y0 + ( y1 - y0 ) * i / n, rad ) ) return false;
		return true;

	};

	// can lamplight get from (x0, y0) to (x1, y1)? Only what stands as high as a house hides it (boxes: the houses,
	// the walls), and nothing within `skip` metres of the lamp (the wall it hangs on).
	const tall = new Map();
	for ( const c of nav.colliders ) {

		if ( c.t === 'c' || ! c.z || c.z[ 0 ] > 1 || c.z[ 1 ] < 3.2 ) continue;
		const ex = Math.abs( c.h[ 0 ] * c.cos ) + Math.abs( c.h[ 1 ] * c.sin ), ey = Math.abs( c.h[ 0 ] * c.sin ) + Math.abs( c.h[ 1 ] * c.cos );
		add( tall, c.c[ 0 ] - ex, c.c[ 1 ] - ey, c.c[ 0 ] + ex, c.c[ 1 ] + ey, c );

	}

	const sees = ( x0, y0, x1, y1, skip = 0.7 ) => {

		const dx = x1 - x0, dy = y1 - y0, len = Math.hypot( dx, dy );
		if ( len <= skip ) return true;
		const tMax = 1 - skip / len, n = Math.max( 1, Math.ceil( len / 2 ) );
		let lastK = NaN;
		for ( let i = 0; i <= n; i ++ ) {

			const sx = x0 + dx * i / n, sy = y0 + dy * i / n, k = Math.floor( sx / G ) * 4096 + Math.floor( sy / G );
			if ( k === lastK ) continue;
			lastK = k;
			const list = tall.get( k );
			if ( ! list ) continue;
			for ( const c of list ) {

				// the segment in the box's frame, against its two slabs
				const ax = x0 - c.c[ 0 ], ay = y0 - c.c[ 1 ];
				const px = ax * c.cos + ay * c.sin, py = - ax * c.sin + ay * c.cos, qx = dx * c.cos + dy * c.sin, qy = - dx * c.sin + dy * c.cos;
				let t0 = 0, t1 = tMax, hit = true;
				for ( let a = 0; a < 2; a ++ ) {

					const o = a ? py : px, d = a ? qy : qx, h = c.h[ a ] - 0.05;
					if ( Math.abs( d ) < 1e-9 ) { if ( Math.abs( o ) > h ) { hit = false; break; } continue; }
					let ta = ( - h - o ) / d, tb = ( h - o ) / d;
					if ( ta > tb ) { const w = ta; ta = tb; tb = w; }
					if ( ta > t0 ) t0 = ta;
					if ( tb < t1 ) t1 = tb;
					if ( t0 > t1 ) { hit = false; break; }

				}

				if ( hit && ( t1 - t0 ) * len > 0.05 ) return false; // (more than a graze of a corner)

			}

		}

		return true;

	};

	return { height, push, out, walkable, clearLine, sees };

}

// ---------------------------------------------------------------------------------------------- the walking graph
function buildGraph( city, gr ) {

	const nodes = [];
	const node = ( x, y, cls, kind = 'line' ) => { nodes.push( { i: nodes.length, x, y, cls, kind, adj: [], w: CLS_W[ cls ] ?? 0.3 } ); return nodes[ nodes.length - 1 ]; };
	const link = ( a, b ) => { if ( a === b || a.adj.includes( b.i ) ) return; a.adj.push( b.i ); b.adj.push( a.i ); };
	const ends = [];
	const near = ( x, y, cls ) => {

		if ( gr.walkable( x, y, 0.35 ) ) return node( x, y, cls );
		return null;

	};

	// the pavements: a line along the middle of each (lanes: one line down the middle), a node every ~5 m
	for ( const s of city.streets ) {

		const [ ax, ay ] = s.a, [ bx, by ] = s.b, len = Math.hypot( bx - ax, by - ay );
		const ux = ( bx - ax ) / len, uy = ( by - ay ) / len, nx = - uy, ny = ux;
		const offs = s.width > s.carriage + 0.5 ? [ - 1, 1 ].map( ( k ) => k * ( s.carriage / 2 + ( s.width - s.carriage ) / 4 ) ) : [ 0 ];
		const sides = [], cut = [];
		for ( const o of offs ) {

			const n = Math.max( 1, Math.round( len / 5 ) ), line = [];
			for ( let i = 0; i <= n; i ++ ) {

				const t = i / n, x = ax + ( bx - ax ) * t + nx * o, y = ay + ( by - ay ) * t + ny * o;
				let nd = null;
				for ( const sh of [ 0, 0.4, - 0.4, 0.8, - 0.8 ] ) if ( ( nd = near( x + nx * sh, y + ny * sh, s.cls ) ) ) break;
				if ( nd ) { nd.street = s.name; line.push( nd ); }

			}

			for ( let i = 0; i + 1 < line.length; i ++ ) {

				const p = line[ i ], q = line[ i + 1 ];
				if ( gr.clearLine( p.x, p.y, q.x, q.y ) ) { link( p, q ); continue; }
				// something stands in the way (a tree in its grate, a bench, goods at the wall: a boulevard's pavement is
				// full of them): round it by a point to one side, or the pavement is cut there and nobody walks it
				const mx = ( p.x + q.x ) / 2, my = ( p.y + q.y ) / 2;
				let done = false;
for ( const sh of [ 0.5, - 0.5, 0.9, - 0.9, 1.3, - 1.3, 1.7, - 1.7, 2.3, - 2.3, 2.9, - 2.9 ] ) { // (the last ones: a step into the carriageway)

					const x = mx + nx * sh, y = my + ny * sh;
					if ( ! gr.walkable( x, y, 0.3 ) || ! gr.clearLine( p.x, p.y, x, y, 0.25 ) || ! gr.clearLine( x, y, q.x, q.y, 0.25 ) ) continue;
					const m = node( x, y, s.cls ); m.street = s.name; m.road = ( gr.height( x, y ) ?? 0 ) < - 0.05; // (off the kerb: a way one takes only if there is no other)
					link( p, m ); link( m, q );
					done = true;
					break;

				}

				if ( ! done ) cut.push( p, q );

			}
			if ( line.length ) { ends.push( line[ 0 ], line[ line.length - 1 ] ); sides.push( line ); }

		}

		// where a pavement is cut for good (no way round on its own side): over to the other one, on both sides of the cut
		if ( sides.length === 2 ) for ( const p of cut ) {

			const other = sides[ sides[ 0 ].includes( p ) ? 1 : 0 ];
			let best = null, bd = 14;
			for ( const o of other ) { const d = Math.hypot( o.x - p.x, o.y - p.y ); if ( d < bd && gr.clearLine( p.x, p.y, o.x, o.y, 0.25 ) ) { bd = d; best = o; } }
			if ( best ) link( p, best );

		}

		// crossing the street at both of its ends and in its middle
		if ( sides.length === 2 ) for ( const f of [ 0, 0.5, 1 ] ) {

			const a = sides[ 0 ][ Math.round( f * ( sides[ 0 ].length - 1 ) ) ], b = sides[ 1 ][ Math.round( f * ( sides[ 1 ].length - 1 ) ) ];
			if ( gr.clearLine( a.x, a.y, b.x, b.y ) ) link( a, b );

		}

	}

	// the plaza: three rings of nodes round the tower
	const plaza = [];
	{

		const R = [ 11, 16.5, 22.5 ], n = 16;
		const rings = R.map( ( r, ri ) => {

			const ring = [];
			for ( let k = 0; k < n; k ++ ) {

				const a = ( k + ri * 0.5 ) / n * TAU, nd = near( r * Math.cos( a ), r * Math.sin( a ), 'plaza' );
				ring.push( nd ); if ( nd ) { nd.kind = 'plaza'; plaza.push( nd ); }

			}

			return ring;

		} );
		for ( let i = 0; i < plaza.length; i ++ ) for ( let j = i + 1; j < plaza.length; j ++ ) {

			const a = plaza[ i ], b = plaza[ j ];
			if ( Math.hypot( a.x - b.x, a.y - b.y ) < 8.5 && gr.clearLine( a.x, a.y, b.x, b.y ) ) link( a, b );

		}

		void rings;

	}

	// the lane inside the town wall: the wall's polygon moved in to where its paving runs
	const wall = [];
	{

		const V = city.wall.verts, n = V.length;
		for ( let e = 0; e < n; e ++ ) {

			const [ x0, y0 ] = V[ e ], [ x1, y1 ] = V[ ( e + 1 ) % n ], len = Math.hypot( x1 - x0, y1 - y0 );
			const ux = ( x1 - x0 ) / len, uy = ( y1 - y0 ) / len;
			let ix = - uy, iy = ux;
			if ( ix * ( - ( x0 + x1 ) / 2 ) + iy * ( - ( y0 + y1 ) / 2 ) < 0 ) { ix = - ix; iy = - iy; } // (towards the centre)
			let bestD = 0, bestN = 0;
			for ( let d = 2.5; d <= 9; d += 0.5 ) {

				let k = 0;
				for ( let t = 0.05; t < 0.96; t += 0.05 ) if ( gr.walkable( x0 + ( x1 - x0 ) * t + ix * d, y0 + ( y1 - y0 ) * t + iy * d, 0.35 ) ) k ++;
				if ( k > bestN ) { bestN = k; bestD = d; }

			}

			if ( bestN < 6 ) continue;
			const m = Math.round( len / 5 );
			let prev = null;
			for ( let i = 1; i < m; i ++ ) {

				const t = i / m, nd = near( x0 + ( x1 - x0 ) * t + ix * bestD, y0 + ( y1 - y0 ) * t + iy * bestD, 'wall' );
				if ( nd ) { nd.kind = 'wall'; wall.push( nd ); if ( prev && gr.clearLine( prev.x, prev.y, nd.x, nd.y ) ) link( prev, nd ); }
				prev = nd;

			}

		}

	}

	// the gates: a node inside and one out on the road beyond (where people come and go)
	const gates = [];
	for ( const e of city.ends ) {

		if ( e.kind !== 'gate' ) continue;
		const [ gx, gy ] = e.pos, [ ox, oy ] = e.out;
		let inner = null, outer = null;
		for ( const d of [ 4, 6, 8 ] ) if ( ( inner = near( gx - ox * d, gy - oy * d, 'gate' ) ) ) break;
		for ( const d of [ 16, 13, 10 ] ) if ( ( outer = near( gx + ox * d, gy + oy * d, 'out' ) ) ) break;
		if ( inner ) { inner.kind = 'gate'; ends.push( inner ); }
		if ( inner && outer && gr.clearLine( inner.x, inner.y, outer.x, outer.y, 0.25 ) ) { outer.kind = 'out'; link( inner, outer ); } else outer = null;
		gates.push( { e, inner, outer, x: gx, y: gy, ox, oy } );

	}

	// the junctions: the ends of the lines, the plaza and the wall lane, to whatever is near and in sight
	const loose = ends.concat( plaza, wall );
	for ( let i = 0; i < ends.length; i ++ ) for ( let j = 0; j < loose.length; j ++ ) {

		const a = ends[ i ], b = loose[ j ];
		if ( a === b || ( a.street && a.street === b.street && a.adj.includes( b.i ) ) ) continue;
		const d = Math.hypot( a.x - b.x, a.y - b.y );
		if ( d < 17 && gr.clearLine( a.x, a.y, b.x, b.y ) ) link( a, b );

	}

	// keep the largest connected part
	const comp = new Int32Array( nodes.length ).fill( - 1 );
	let best = - 1, bestN = 0;
	for ( let s = 0, c = 0; s < nodes.length; s ++ ) {

		if ( comp[ s ] >= 0 ) continue;
		const stack = [ s ]; comp[ s ] = c; let k = 0;
		while ( stack.length ) { const u = stack.pop(); k ++; for ( const v of nodes[ u ].adj ) if ( comp[ v ] < 0 ) { comp[ v ] = c; stack.push( v ); } }
		if ( k > bestN ) { bestN = k; best = c; }
		c ++;

	}

	for ( const n of nodes ) n.ok = comp[ n.i ] === best;
	const live = nodes.filter( ( n ) => n.ok );
	// a grid of nodes for "the nearest node"
	const NG = 8, ngrid = new Map();
	for ( const n of live ) { const k = Math.floor( n.x / NG ) * 4096 + Math.floor( n.y / NG ); ( ngrid.get( k ) || ngrid.set( k, [] ).get( k ) ).push( n ); }
	const nearest = ( x, y, maxD = 16, see = true ) => {

		let bn = null, bd = maxD;
		const r = Math.ceil( maxD / NG );
		const cx = Math.floor( x / NG ), cy = Math.floor( y / NG );
		const cand = [];
		for ( let i = - r; i <= r; i ++ ) for ( let j = - r; j <= r; j ++ ) { const l = ngrid.get( ( cx + i ) * 4096 + cy + j ); if ( l ) for ( const n of l ) { const d = Math.hypot( n.x - x, n.y - y ); if ( d < maxD ) cand.push( [ d, n ] ); } }
		cand.sort( ( a, b ) => a[ 0 ] - b[ 0 ] );
		for ( const [ d, n ] of cand ) { if ( ! see || gr.clearLine( x, y, n.x, n.y, 0.25 ) ) { bn = n; bd = d; break; } }
		void bd;
		return bn;

	};

	// A* over the graph
	const g = new Float64Array( nodes.length ), from = new Int32Array( nodes.length ), seen = new Int32Array( nodes.length );
	let stamp = 0;
	const path = ( a, b ) => {

		if ( ! a || ! b ) return null;
		if ( a === b ) return [ a ];
		stamp ++;
		const open = [ a.i ];
		g[ a.i ] = 0; from[ a.i ] = - 1; seen[ a.i ] = stamp;
		const f = new Map( [ [ a.i, Math.hypot( a.x - b.x, a.y - b.y ) ] ] ), closed = new Set();
		while ( open.length ) {

			let bi = 0;
			for ( let i = 1; i < open.length; i ++ ) if ( f.get( open[ i ] ) < f.get( open[ bi ] ) ) bi = i;
			const u = open[ bi ]; open[ bi ] = open[ open.length - 1 ]; open.pop();
			if ( u === b.i ) {

				const out = [];
				for ( let v = u; v >= 0; v = from[ v ] ) out.push( nodes[ v ] );
				return out.reverse();

			}

			closed.add( u );
			const nu = nodes[ u ];
			for ( const v of nu.adj ) {

				if ( closed.has( v ) ) continue;
				const nv = nodes[ v ];
				// (a little dearer: crossing the carriageway, and the lanes; the street out of the gate only to go out)
				const cost = Math.hypot( nv.x - nu.x, nv.y - nu.y ) * ( nv.cls === 'lane' || nv.cls === 'wall' ? 1.6 : nv.road ? 3 : 1 ) + ( nv.kind === 'out' && nv !== b ? 1e4 : 0 );
				const gv = g[ u ] + cost;
				if ( seen[ v ] === stamp && gv >= g[ v ] ) continue;
				if ( seen[ v ] !== stamp ) open.push( v );
				seen[ v ] = stamp; g[ v ] = gv; from[ v ] = u;
				f.set( v, gv + Math.hypot( nv.x - b.x, nv.y - b.y ) );

			}

		}

		return null;

	};

	return { nodes, live, plaza: plaza.filter( ( n ) => n.ok ), wall: wall.filter( ( n ) => n.ok ), gates, nearest, path };

}

// ---------------------------------------------------------------------------------------------- places
function buildPlaces( city, gr, graph, rnd ) {

	const S = city.spots;
	const P = { window: [], seat: [], awning: [], door: [], knot: [], ringLamps: [], gatePosts: [] };
	const attach = ( x, y, maxD = 14 ) => graph.nearest( x, y, maxD, true );

	for ( const s of ( S.shop || [] ).concat( S.cafe || [], S.hotel || [] ) ) {

		const [ fx, fy ] = s.face;
		for ( const off of ( s.width > 8 ? [ - 2.2, 2.2 ] : [ 0 ] ) ) {

			const x = s.pos[ 0 ] + fx * 1.0 + fy * off, y = s.pos[ 1 ] + fy * 1.0 - fx * off;
			if ( ! gr.walkable( x, y ) ) continue;
			const node = attach( x, y );
			if ( node ) P.window.push( { x, y, yaw: yawOf( - fx, - fy ), node, busy: null } );

		}

	}

	const seat = ( s, kind, h ) => {

		const [ fx, fy ] = s.face, px = fy, py = - fx;
		const offs = kind === 'bench' ? [ - 0.42, 0.42 ] : [ 0 ];
		const app = kind === 'bench' ? 0.75 : - 0.55; // (to a bench from the front; to a chair from behind)
		const group = [];
		for ( const o of offs ) {

			const x = s.pos[ 0 ] + px * o - fx * 0.12, y = s.pos[ 1 ] + py * o - fy * 0.12;
			let ax = x + fx * app, ay = y + fy * app;
			if ( ! gr.walkable( ax, ay, 0.25 ) ) { ax = x - px * 0.6; ay = y - py * 0.6; if ( ! gr.walkable( ax, ay, 0.25 ) ) { ax = x + px * 0.6; ay = y + py * 0.6; if ( ! gr.walkable( ax, ay, 0.25 ) ) continue; } }
			const node = attach( ax, ay );
			if ( ! node ) continue;
			const st = { kind, x, y, ax, ay, yaw: yawOf( fx, fy ), h, node, busy: null, group };
			group.push( st ); P.seat.push( st );

		}

	};

	for ( const s of S.bench || [] ) seat( s, 'bench', 0.46 );
	for ( const s of S.chair || [] ) seat( s, 'chair', 0.47 );

	for ( const s of S.awning || [] ) {

		const [ fx, fy ] = s.face, px = fy, py = - fx, w = ( s.width || 3 ) / 2 - 0.4;
		for ( const o of [ - w, 0, w ] ) {

			const x = s.pos[ 0 ] + fx * 0.7 + px * o, y = s.pos[ 1 ] + fy * 0.7 + py * o;
			if ( ! gr.walkable( x, y, 0.28 ) ) continue;
			const node = attach( x, y );
			if ( node ) P.awning.push( { x, y, yaw: yawOf( fx, fy ) + rnd.range( - 0.4, 0.4 ), node, busy: null } );

		}

	}

	for ( const s of ( S.house || [] ).concat( S.shop || [], S.hotel || [] ) ) {

		const [ fx, fy ] = s.face;
		const ax = s.pos[ 0 ] + fx * 1.1, ay = s.pos[ 1 ] + fy * 1.1;
		if ( ! gr.walkable( ax, ay ) ) continue;
		const node = attach( ax, ay, 18 );
		if ( node ) P.door.push( { x: s.pos[ 0 ] + fx * 0.1, y: s.pos[ 1 ] + fy * 0.1, ax, ay, yaw: yawOf( - fx, - fy ), node } );

	}

	// lamps: a place to stand by each (facing it), for knots on the plaza and the lamplighter's round of the ring
	const lampStand = ( l ) => {

		let best = null;
		for ( let k = 0; k < 8; k ++ ) {

			const a = k / 8 * TAU, x = l.pos[ 0 ] + Math.cos( a ) * 0.95, y = l.pos[ 1 ] + Math.sin( a ) * 0.95;
			if ( ! gr.walkable( x, y, 0.28 ) ) continue;
			const node = attach( x, y, 12 );
			if ( ! node ) continue;
			const d = Math.hypot( node.x - x, node.y - y );
			if ( ! best || d < best.d ) best = { x, y, d, node, yaw: yawOf( l.pos[ 0 ] - x, l.pos[ 1 ] - y ) };

		}

		return best;

	};

	for ( const l of S.lamp || [] ) {

		const r = Math.hypot( l.pos[ 0 ], l.pos[ 1 ] );
		if ( l.asset === 'wall_lantern' ) continue;
		if ( r < 29 ) {

			// a knot of two or three a couple of metres off the lamp
			for ( let k = 0; k < 6; k ++ ) {

				const a = rnd() * TAU, cx = l.pos[ 0 ] + Math.cos( a ) * 2.0, cy = l.pos[ 1 ] + Math.sin( a ) * 2.0;
				const slots = [];
				for ( let m = 0; m < 3; m ++ ) {

					const b = a + m / 3 * TAU + 0.3, x = cx + Math.cos( b ) * 0.62, y = cy + Math.sin( b ) * 0.62;
					if ( gr.walkable( x, y, 0.3 ) ) slots.push( { x, y, yaw: yawOf( cx - x, cy - y ), busy: null } );

				}

				const node = attach( cx, cy, 14 );
				if ( slots.length === 3 && node ) { P.knot.push( { x: cx, y: cy, slots, node } ); break; }

			}

		} else if ( r > 52 && r < 80 ) {

			const st = lampStand( l );
			if ( st ) P.ringLamps.push( Object.assign( st, { a: Math.atan2( l.pos[ 1 ], l.pos[ 0 ] ) } ) );

		}

	}

	P.ringLamps.sort( ( a, b ) => a.a - b.a );
	for ( const s of P.knot ) for ( const sl of s.slots ) sl.knot = s;

	// at each gate, inside: one or two standing by the arch
	for ( const g of graph.gates ) {

		const px = g.oy, py = - g.ox;
		const posts = [];
		for ( const [ d, o ] of [ [ 2.6, 2.4 ], [ 2.8, - 2.6 ], [ 4, 3.2 ], [ 4, - 3.2 ] ] ) {

			const x = g.x - g.ox * d + px * o, y = g.y - g.oy * d + py * o;
			if ( gr.walkable( x, y, 0.3 ) ) posts.push( { x, y, yaw: yawOf( - g.ox * 0.6 - px * Math.sign( o ) * 0.8, - g.oy * 0.6 - py * Math.sign( o ) * 0.8 ), busy: null, gate: g } );
			if ( posts.length === 2 ) break;

		}

		P.gatePosts.push( posts );

	}

	return P;

}

// ---------------------------------------------------------------------------------------------- the people
const ARCH = {
	gent: { mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.COAT ], hats: [ [ PART.BOWLER, 0.5 ], [ PART.TOPHAT, 0.35 ], [ PART.CAP, 0.1 ] ], collar: 0.4, umb: 0.8, lantern: 0.22, h: [ 0.98, 1.08 ], w: [ 0.95, 1.12 ], v: [ 1.2, 1.45 ],
		coat: [ 'charcoal', 'black', 'navy', 'slate', 'green', 'umber', 'brown', 'charcoal', 'navy' ], lower: [ 'charcoal', 'black', 'grey', 'taupe', 'slate' ], hat: [ 'black', 'black', 'charcoal', 'brown', 'umber' ], acc: [ 'cream', 'oxblood', 'black', 'grey', 'dove', 'ochre' ] },
	lady: { hair: 2, mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.SKIRT ], hats: [ [ PART.WIDEHAT, 0.45 ], [ PART.BONNET, 0.4 ] ], shawl: 0.5, bustle: 0.55, umb: 0.85, lantern: 0.18, h: [ 0.93, 1.0 ], w: [ 0.9, 1.02 ], v: [ 1.1, 1.35 ],
		coat: [ 'black', 'charcoal', 'navy', 'plum', 'green', 'oxblood', 'slate' ], lower: [ 'oxblood', 'navy', 'green', 'plum', 'umber', 'slate', 'rust', 'moss', 'taupe', 'charcoal' ], hat: [ 'black', 'umber', 'cream', 'plum', 'ochre', 'oxblood' ], acc: [ 'ochre', 'cream', 'dove', 'grey', 'oxblood', 'moss', 'taupe' ] },
	worker: { mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.JACKET, PART.CAP ], collar: 0.5, umb: 0.15, lantern: 0.35, h: [ 0.95, 1.05 ], w: [ 1.0, 1.15 ], v: [ 1.25, 1.5 ],
		coat: [ 'umber', 'brown', 'moss', 'slate', 'grey', 'taupe', 'navy' ], lower: [ 'brown', 'grey', 'charcoal', 'umber', 'taupe' ], hat: [ 'grey', 'brown', 'charcoal', 'slate' ], acc: [ 'rust', 'ochre', 'cream', 'oxblood' ] },
	boy: { mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.JACKET, PART.CAP ], h: [ 0.58, 0.7 ], w: [ 1.02, 1.1 ], head: 1.28, v: [ 1.2, 1.4 ], umb: 0, lantern: 0.1,
		coat: [ 'navy', 'umber', 'grey', 'brown' ], lower: [ 'grey', 'charcoal', 'brown' ], hat: [ 'grey', 'charcoal', 'navy' ], acc: [ 'cream', 'rust' ] },
	girl: { hair: 1, mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.SKIRT, PART.BONNET ], h: [ 0.56, 0.68 ], w: [ 1.0, 1.08 ], head: 1.28, v: [ 1.2, 1.4 ], umb: 0, lantern: 0.1, shawl: 0.4,
		coat: [ 'navy', 'oxblood', 'green', 'plum' ], lower: [ 'oxblood', 'navy', 'ochre', 'moss', 'dove' ], hat: [ 'cream', 'dove', 'ochre' ], acc: [ 'cream', 'ochre', 'dove' ] },
	watchman: { mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.COAT, PART.CAPE, PART.KEPI, PART.LANTERN ], h: [ 1.02, 1.06 ], w: [ 1.08, 1.14 ], v: [ 0.9, 0.95 ], umb: 0, lantern: 1,
		coat: [ 'navy' ], lower: [ 'black' ], hat: [ 'black' ], acc: [ 'black' ] },
	lamplighter: { mask: [ PART.LEGS, PART.TORSO, PART.ARMS, PART.HEAD, PART.JACKET, PART.CAP, PART.POLE, PART.LANTERN, PART.COLLAR ], h: [ 0.98, 1.0 ], w: [ 1.0, 1.05 ], v: [ 1.15, 1.2 ], umb: 0, lantern: 1,
		coat: [ 'umber' ], lower: [ 'charcoal' ], hat: [ 'charcoal' ], acc: [ 'rust' ] },
};

function makePerson( id, arch, rnd ) {

	const A = ARCH[ arch ];
	let mask = 0;
	for ( const p of A.mask ) mask |= 1 << p;
	if ( A.hats ) { let r = rnd(); for ( const [ p, w ] of A.hats ) { if ( r < w ) { mask |= 1 << p; break; } r -= w; } }
	if ( A.collar && rnd() < A.collar ) mask |= 1 << PART.COLLAR;
	if ( A.shawl && rnd() < A.shawl ) mask |= 1 << PART.SHAWL;
	if ( A.bustle && rnd() < A.bustle ) mask |= 1 << PART.BUSTLE;
	if ( A.hair ) mask |= ( 1 << PART.HAIR ) | ( A.hair === 2 ? 1 << PART.BUN : 0 );
	else if ( ! ( mask & ( ( 1 << PART.BOWLER ) | ( 1 << PART.TOPHAT ) | ( 1 << PART.CAP ) ) ) ) mask |= 1 << PART.HAIR;
	const lantern = A.lantern >= 1 || rnd() < A.lantern;
	if ( lantern ) mask |= 1 << PART.LANTERN;
	const hasUmb = rnd() < A.umb;
	if ( hasUmb ) mask |= 1 << PART.UMBRELLA;
	const col = ( list ) => WOOL[ rnd.pick( list ) ];
	const coat = col( A.coat );
	const p = {
		id, arch, mask, lantern, hasUmb,
		hs: rnd.range( ...A.h ), ws: rnd.range( ...A.w ), headK: A.head || 1,
		pal: [ coat, rnd() < 0.3 && arch === 'gent' ? coat : col( A.lower ), col( A.hat ), col( A.acc ) ],
		vBase: rnd.range( ...A.v ), keep: rnd.range( 0.25, 0.7 ), curious: rnd() < 0.65, umbThr: rnd.range( 0.12, 0.32 ), stormHome: rnd() < 0.8,
		x: 0, y: 0, z: 0, yaw: 0, px: 0, py: 0, pz: 0, pyaw: 0,
		ph: rnd() * TAU, A: 0, sit: 0, hy: 0, pph: 0, pA: 0, psit: 0, phy: 0,
		hold: 0, umb: 0, hunch: 0, pole: 0, seatLift: 0, speed: 0, v: 0, avoid: 0, slow: 1,
		state: 'idle', timer: 0, path: null, pi: 0, goal: null, fade: 1, out: true, fresh: true,
		lr: 0, lg: 0, lb: 0, ldx: 0, ldy: 0, ldz: 1, lightN: 0, headT: 0, headTimer: rnd() * 5, stuck: 0, think: rnd() * 2,
		leader: null, follower: null, side: 1, held: null, role: 'walker', anim: 0, crowd: 1, sep: 0,
	};
	if ( arch === 'lamplighter' ) { p.hold = 1; p.pole = 0; }
	return p;

}

// ---------------------------------------------------------------------------------------------- init
export async function init( L ) {

	const { THREE, eng, city, nav } = L;
	const W = L.weather;
	const Q = new URLSearchParams( location.search );
	const rnd = rng( + Q.get( 'seed' ) || 1890 );
	const t0 = performance.now();
	const gr = buildGround( nav );
	const graph = buildGraph( city, gr );
	if ( graph.live.length < 10 ) throw new Error( 'no walking graph' );
	const places = buildPlaces( city, gr, graph, rnd );
	const N = Math.max( 0, Math.floor( L.budget.people ) );
	const fig = createFigures( L, N );
	eng.scene.add( fig.mesh, fig.blobs );
	// tuning from the address bar while calibrating: ?pp_lamp= ?pp_amb= ?pp_moon= ?pp_rim=
	for ( const [ k, u ] of [ [ 'lamp', fig.U.kLamp ], [ 'amb', fig.U.kAmb ], [ 'moon', fig.U.kMoon ], [ 'rim', fig.U.kRim ] ] ) { const v = parseFloat( Q.get( 'pp_' + k ) ); if ( isFinite( v ) ) u.value = v; }

	// ------------------------------------------------------------------ the cast
	const people = [];
	const live = graph.live;
	const weighted = ( list, w = ( n ) => n.w ) => { let s = 0; for ( const n of list ) s += w( n ); let r = rnd() * s; for ( const n of list ) { r -= w( n ); if ( r <= 0 ) return n; } return list[ list.length - 1 ]; };
	const pickArch = () => { const r = rnd(); return r < 0.38 ? 'gent' : r < 0.78 ? 'lady' : 'worker'; };
	let id = 0;
	const add = ( arch, role ) => { if ( people.length >= N ) return null; const p = makePerson( id ++, arch, rnd ); p.role = role; people.push( p ); return p; };
	if ( N >= 24 && places.ringLamps.length > 3 ) add( 'lamplighter', 'lamplighter' );
	if ( N >= 20 && graph.wall.length > 6 ) add( 'watchman', 'watchman' );
	{

		const per = N >= 60 ? 2 : 1;
		for ( const posts of places.gatePosts ) for ( let k = 0; k < Math.min( per, posts.length ); k ++ ) {

			const p = add( k === 0 ? 'worker' : pickArch(), 'post' );
			if ( ! p ) break;
			p.held = posts[ k ]; posts[ k ].busy = p;
			if ( k === 0 && ! p.lantern ) { p.lantern = true; p.mask |= 1 << PART.LANTERN; }

		}

	}

	// knots on the plaza
	{

		const want = Math.floor( N * 0.1 );
		let n = 0;
		for ( const k of places.knot ) {

			if ( n >= want ) break;
			const m = rnd() < 0.5 ? 2 : 3;
			for ( let i = 0; i < m && n < want; i ++ ) { const p = add( pickArch(), 'walker' ); if ( ! p ) break; p.held = k.slots[ i ]; k.slots[ i ].busy = p; p.state = 'talk'; p.timer = rnd.range( 20, 120 ); n ++; }

		}

	}

	// the rest walk; a quarter of them in pairs (an adult and a child, or two adults)
	while ( people.length < N ) {

		const p = add( pickArch(), 'walker' );
		if ( ! p ) break;
		if ( people.length < N && rnd() < 0.3 ) {

			const kid = rnd() < 0.35;
			const q = add( kid ? ( rnd() < 0.5 ? 'boy' : 'girl' ) : ( p.arch === 'lady' ? ( rnd() < 0.6 ? 'gent' : 'lady' ) : 'lady' ), 'follower' );
			if ( q ) { q.leader = p; p.follower = q; q.side = rnd() < 0.5 ? 1 : - 1; q.vBase = p.vBase; if ( kid ) { q.hasUmb = false; q.mask &= ~ ( 1 << PART.UMBRELLA ); } }

		}

	}

	// ------------------------------------------------------------------ places and paths
	const near0 = clamp( N / 400, 0.12, 0.4 );
	const player = L.player;
	// where the streets should be busy: about the walker; from outside the wall, about the street inside the gate
	const hub = { x: 0, y: 0 };
	const nearWalker = () => { const d = Math.hypot( player.x, player.y ), R = city.wall.radius - 24, k = d > R ? R / d : 1; hub.x = player.x * k; hub.y = player.y * k; };
	nearWalker();
	const occlude = Q.get( 'pp_occl' ) !== '0'; // (?pp_occl=0: the lanterns light people through the houses, as they did)
	const dry = () => W.rain < 0.1;
	const wet = () => W.rain > 0.2;
	const stormy = () => W.storm > 0.5 || W.rain > 0.93;
	const pathTo = ( p, node, end ) => {

		const from = graph.nearest( p.x, p.y, 20, true ) || graph.nearest( p.x, p.y, 40, false );
		const route = graph.path( from, node );
		if ( ! route ) return false;
		const pts = route.map( ( n ) => ( { x: n.x, y: n.y } ) );
		if ( end ) pts.push( { x: end.x, y: end.y } );
		// (from where one stands: skip the first node if it is behind)
		if ( pts.length > 1 ) { const a = pts[ 0 ], b = pts[ 1 ]; if ( ( a.x - p.x ) * ( b.x - a.x ) + ( a.y - p.y ) * ( b.y - a.y ) < 0 && gr.clearLine( p.x, p.y, b.x, b.y, 0.25 ) ) pts.shift(); }
		pts.unshift( { x: p.x, y: p.y } );
		p.path = pts; p.pi = 1; p.state = 'walk'; p.stuck = 0;
		return true;

	};
	const release = ( p ) => { if ( p.held && p.held.busy === p ) p.held.busy = null; p.held = null; };
	const nearbyFree = ( list, p, maxD, ok = () => true ) => {

		let cand = [];
		for ( const s of list ) { if ( s.busy || ! ok( s ) ) continue; const d = Math.hypot( s.x - p.x, s.y - p.y ); if ( d < maxD ) cand.push( [ d, s ] ); }
		if ( ! cand.length ) return null;
		cand.sort( ( a, b ) => a[ 0 ] - b[ 0 ] );
		cand = cand.slice( 0, 4 );
		return rnd.pick( cand )[ 1 ];

	};
	const camTown = { x: 0, y: 0 };
	const doorNear = ( x, y, minD = 0, maxD = 60 ) => {

		let best = null, bd = Infinity;
		for ( let k = 0; k < 40; k ++ ) {

			const d = rnd.pick( places.door ), dist = Math.hypot( d.x - x, d.y - y );
			if ( dist >= minD && dist < maxD && dist < bd ) { best = d; bd = dist; }

		}

		return best;

	};

	// what a walker does next
	const choose = ( p ) => {

		release( p );
		const f = p.follower;
		if ( stormy() && p.stormHome && p.role !== 'post' && p.role !== 'watchman' ) {

			const d = doorNear( p.x, p.y, 0, 50 ) || doorNear( p.x, p.y, 0, 200 );
			if ( d && pathTo( p, d.node, { x: d.ax, y: d.ay } ) ) { p.goal = { type: 'door', door: d }; return; }

		}

		const r = rnd(), alone = ! f;
		if ( wet() && ! ( p.umb > 0.5 || p.hasUmb ) && r < 0.6 && alone ) {

			const s = nearbyFree( places.awning, p, 60 );
			if ( s && pathTo( p, s.node, s ) ) { s.busy = p; p.held = s; p.goal = { type: 'awning', spot: s }; return; }

		}

		if ( dry() && r < 0.22 ) {

			// a seat: a pair takes both of a bench
			const s = nearbyFree( places.seat, p, 55, ( s ) => alone || ( s.group.length === 2 && s.group.every( ( q ) => ! q.busy ) ) );
			if ( s && pathTo( p, s.node, { x: s.ax, y: s.ay } ) ) { s.busy = p; p.held = s; p.goal = { type: 'seat', spot: s }; return; }

		}

		if ( r < 0.42 ) {

			const s = nearbyFree( places.window, p, 50 );
			if ( s && pathTo( p, s.node, s ) ) { s.busy = p; p.held = s; p.goal = { type: 'window', spot: s }; return; }

		}

		if ( r < 0.5 && alone && ! stormy() ) {

			const s = nearbyFree( places.knot.flatMap( ( k ) => k.slots ), p, 70 );
			if ( s && pathTo( p, s.knot.node, s ) ) { s.busy = p; p.held = s; p.goal = { type: 'knot', spot: s }; return; }

		}

		if ( r < 0.56 ) {

			const d = doorNear( p.x, p.y, 8, 60 );
			if ( d && pathTo( p, d.node, { x: d.ax, y: d.ay } ) ) { p.goal = { type: 'door', door: d }; return; }

		}

		if ( r < 0.59 ) {

			const g = rnd.pick( graph.gates );
			if ( g.outer && pathTo( p, g.outer ) ) { p.goal = { type: 'gate', gate: g }; return; }

		}

		// a stroll to somewhere 25-90 m off, the busy streets likelier
		nearWalker();
		for ( let k = 0; k < 12; k ++ ) {

			// (busier near the walker: what is far off is not seen; the fewer people, the more this matters)
			const n = weighted( live, ( n ) => n.w * ( near0 + ( 1 - near0 ) * 6 * Math.exp( - Math.hypot( n.x - hub.x, n.y - hub.y ) / 40 ) ) );
			const d = Math.hypot( n.x - p.x, n.y - p.y );
			if ( n.kind === 'out' || d < 20 || d > 95 ) continue;
			if ( pathTo( p, n ) ) { p.goal = { type: 'stroll' }; return; }

		}

		const n = graph.nearest( p.x, p.y, 30, false );
		if ( n && pathTo( p, rnd.pick( n.adj.map( ( i ) => graph.nodes[ i ] ) ) || n ) ) { p.goal = { type: 'stroll' }; return; }
		p.state = 'idle'; p.timer = 3;

	};

	// ------------------------------------------------------------------ where everyone starts
	const place = ( p, x, y, yaw ) => { p.x = x; p.y = y; p.yaw = yaw; p.z = gr.height( x, y ) ?? 0; p.fresh = true; };
	for ( const p of people ) {

		if ( p.role === 'post' ) { place( p, p.held.x, p.held.y, p.held.yaw ); p.state = 'post'; p.timer = rnd.range( 20, 60 ); continue; }
		if ( p.state === 'talk' ) { place( p, p.held.x, p.held.y, p.held.yaw ); continue; }
		if ( p.role === 'follower' ) continue;
		if ( p.role === 'lamplighter' ) {

			p.lamp = Math.floor( rnd() * places.ringLamps.length );
			const l = places.ringLamps[ p.lamp ];
			place( p, l.node.x, l.node.y, 0 );
			pathTo( p, l.node, l ); p.goal = { type: 'lamp', lamp: l };
			continue;

		}

		if ( p.role === 'watchman' ) {

			// a beat of ~50 m of the wall lane
			let n = rnd.pick( graph.wall );
			const beat = [ n ];
			for ( let k = 0; k < 10; k ++ ) { const nx = n.adj.map( ( i ) => graph.nodes[ i ] ).find( ( m ) => m.kind === 'wall' && ! beat.includes( m ) ); if ( ! nx ) break; beat.push( nx ); n = nx; }
			p.beat = beat; p.beatEnd = 1;
			place( p, beat[ 0 ].x, beat[ 0 ].y, 0 );
			pathTo( p, beat[ beat.length - 1 ] ); p.goal = { type: 'beat' };
			continue;

		}

		// walkers: somewhere along a stroll already, or sitting / looking in a window when it is dry
		// (as a stroll is chosen: more of them near where the walker starts, so the first street is not empty)
		const n = weighted( live, ( n ) => n.kind === 'out' ? 0 : n.w * ( near0 + ( 1 - near0 ) * 6 * Math.exp( - Math.hypot( n.x - hub.x, n.y - hub.y ) / 40 ) ) );
		place( p, n.x + rnd.range( - 0.5, 0.5 ), n.y + rnd.range( - 0.5, 0.5 ), rnd() * TAU );
		if ( ! gr.walkable( p.x, p.y, 0.25 ) ) { p.x = n.x; p.y = n.y; }
		choose( p );
		if ( p.state === 'walk' && p.path && p.path.length > 2 && p.goal.type === 'stroll' ) {

			// (already part way)
			const k = 1 + Math.floor( rnd() * ( p.path.length - 2 ) );
			const a = p.path[ k ];
			place( p, a.x, a.y, 0 ); p.pi = k + 1;
			p.yaw = yawOf( p.path[ k + 1 ].x - a.x, p.path[ k + 1 ].y - a.y );

		}

		if ( p.goal && p.goal.type === 'seat' ) { const s = p.goal.spot; place( p, s.x, s.y, s.yaw ); p.state = 'sit'; p.sit = 1; p.timer = rnd.range( 20, 120 ); p.seatLift = s.h - 0.47 * p.hs; }
		else if ( p.goal && p.goal.type === 'window' ) { const s = p.goal.spot; place( p, s.x, s.y, s.yaw ); p.state = 'stand'; p.timer = rnd.range( 4, 14 ); }

	}

	for ( const q of people ) if ( q.role === 'follower' ) {

		const p = q.leader;
		const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw );
		place( q, p.x + fy * 0.62 * q.side, p.y - fx * 0.62 * q.side, p.yaw );
		if ( ! gr.walkable( q.x, q.y, 0.25 ) ) { q.x = p.x - fx * 0.8; q.y = p.y - fy * 0.8; }
		if ( p.state === 'sit' && p.held && p.held.group ) {

			const other = p.held.group.find( ( s ) => s !== p.held && ! s.busy );
			if ( other ) { other.busy = q; q.held = other; place( q, other.x, other.y, other.yaw ); q.state = 'sit'; q.sit = 1; q.seatLift = other.h - 0.47 * q.hs; }

		}

		if ( q.state !== 'sit' ) q.state = 'follow';

	}

	// ------------------------------------------------------------------ moving
	const grid = new Map(), GC = 2;
	const neighbours = ( p, out ) => {

		out.length = 0;
		const cx = Math.floor( p.x / GC ), cy = Math.floor( p.y / GC );
		for ( let i = - 1; i <= 1; i ++ ) for ( let j = - 1; j <= 1; j ++ ) { const l = grid.get( ( cx + i ) * 4096 + cy + j ); if ( l ) for ( const q of l ) if ( q !== p ) out.push( q ); }
		return out;

	};
	const nb = [];
	// step (x, y) by (dx, dy), out of colliders, onto walkable ground; false: could not
	const moveBy = ( p, dx, dy, rad = 0.27 ) => {

		let x = p.x + dx, y = p.y + dy;
		if ( gr.push( x, y, rad ) ) { x = gr.out.x; y = gr.out.y; }
		const h = gr.height( x, y, p.z + 0.15 );
		if ( h === null ) return false;
		p.x = x; p.y = y; p.z += ( h - p.z ) * 0.5;
		return true;

	};
	const turnTo = ( p, yaw, dt, rate = 5 ) => { p.yaw += wrap( yaw - p.yaw ) * Math.min( 1, dt * rate ); };
	// the walk: stride for the speed over the ground, so the feet do not slide
	const stride = ( p, v, dt ) => {

		const leg = J.HIP * p.hs, step = clamp( 0.42 + 0.24 * v, 0.4, 0.9 ) * p.hs;
		const At = v > 0.05 ? Math.asin( clamp( step / ( 2 * leg ), 0, 0.6 ) ) * smooth( 0.05, 0.5, v ) : 0;
		p.A += ( At - p.A ) * Math.min( 1, dt * 6 );
		p.ph += ( v > 0.05 ? Math.PI * v / step : 0.55 ) * dt;
		if ( p.ph > 1000 * TAU ) { p.ph -= 1000 * TAU; p.pph -= 1000 * TAU; }

	};
	const avoidPlayer = ( p, dt ) => {

		// the walker is a person too: slow, step aside, stop; and look
		const rx = player.x - p.x, ry = player.y - p.y, d = Math.hypot( rx, ry );
		p.slow = 1;
		let side = 0;
		if ( d < 4 && p.state === 'walk' || p.state === 'follow' && d < 4 ) {

			const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw );
			const ahead = rx * fx + ry * fy, lat = fx * ry - fy * rx; // lat > 0: the walker is on the left
			if ( ahead > - 0.3 && Math.abs( lat ) < 1.2 ) side = ( lat >= 0 ? 1 : - 1 ) * ( 1.25 - Math.abs( lat ) );
			if ( ahead > 0 ) p.slow = smooth( 0.65, 2.6, d ) * 0.85 + 0.15 * smooth( 0.65, 1.2, d );

		}

		p.avoid += ( side - p.avoid ) * Math.min( 1, dt * 4 );
		// standing: make room
		if ( d < 0.95 && p.state !== 'walk' && p.state !== 'sit' && p.state !== 'sitdown' && p.state !== 'standup' && p.state !== 'frozen' && d > 1e-3 ) moveBy( p, - rx / d * ( 0.95 - d ) * Math.min( 1, dt * 3 ), - ry / d * ( 0.95 - d ) * Math.min( 1, dt * 3 ) );
		// look at the walker
		if ( p.curious && d < 5 && d > 0.3 ) {

			const rel = wrap( yawOf( rx, ry ) - p.yaw );
			if ( Math.abs( rel ) < 1.7 ) { p.headT = clamp( rel, - 1.1, 1.1 ); p.headTimer = 1.5; }

		}

		return d;

	};

	const walk = ( p, dt ) => {

		const path = p.path;
		if ( ! path || p.pi >= path.length ) { arrive( p ); return; }
		const a = path[ p.pi - 1 ], b = path[ p.pi ];
		const sx = b.x - a.x, sy = b.y - a.y, sl = Math.hypot( sx, sy ) || 1e-3, ux = sx / sl, uy = sy / sl;
		const along = ( p.x - a.x ) * ux + ( p.y - a.y ) * uy;
		const last = p.pi === path.length - 1;
		if ( ! last && along > sl - 0.9 ) { p.pi ++; walk( p, dt ); return; }
		const distB = Math.hypot( b.x - p.x, b.y - p.y );
		if ( last && distB < 0.12 ) { arrive( p ); return; }
		if ( dt === 0 ) return;
		// keep to the right of the way, aside for the walker; straight onto the last point
		const rx = uy, ry = - ux;
		const lat = ( p.keep + p.avoid * 1.1 + p.sep ) * ( last ? Math.min( 1, distB / 2.5 ) : 1 );
		const t = Math.min( sl, Math.max( 0, along ) + 1.4 );
		const tx = a.x + ux * t + rx * lat, ty = a.y + uy * t + ry * lat;
		let dx = tx - p.x, dy = ty - p.y;
		const dl = Math.hypot( dx, dy ) || 1;
		dx /= dl; dy /= dl;
		const rain = smooth( 0.2, 0.7, W.rain ), umbOpen = p.umb > 0.5;
		let vt = p.vBase * ( 1 + rain * ( umbOpen ? 0.18 : 0.35 ) ) * p.slow * p.crowd;
		if ( last ) vt = Math.min( vt, distB * 1.4 + 0.2 );
		p.v += clamp( vt - p.v, - 3 * dt, 1.5 * dt );
		const ox = p.x, oy = p.y;
		if ( ! moveBy( p, dx * p.v * dt, dy * p.v * dt ) && ! moveBy( p, ux * p.v * dt, uy * p.v * dt ) ) {

			p.stuck += dt;
			if ( p.stuck > 2.5 ) { p.stuck = 0; if ( ! last ) p.pi ++; else arrive( p ); }

		}

		const moved = Math.hypot( p.x - ox, p.y - oy );
		if ( moved > 1e-4 ) turnTo( p, yawOf( p.x - ox, p.y - oy ), dt, 6 );
		p.speed = dt > 0 ? moved / dt : 0;

	};

	const arrive = ( p ) => {

		p.path = null;
		const g = p.goal || { type: 'stroll' };
		switch ( g.type ) {

			case 'window': p.state = 'stand'; p.timer = rnd.range( 4, 14 ); break;
			case 'awning': p.state = 'shelter'; p.timer = rnd.range( 8, 20 ); break;
			case 'knot': p.state = 'talk'; p.timer = rnd.range( 25, 90 ); break;
			case 'seat': { const s = g.spot; p.state = 'sitdown'; p.timer = 0; p.from = { x: p.x, y: p.y }; p.seatLift = s.h - 0.47 * p.hs; break; }
			case 'door': p.state = 'enter'; p.timer = 0; p.from = { x: p.x, y: p.y }; break;
			case 'gate': p.state = 'leave'; p.timer = 0; break;
			case 'lamp': p.state = 'tend'; p.timer = 0; break;
			case 'beat': p.state = 'pause'; p.timer = rnd.range( 5, 12 ); break;
			default: p.state = 'idle'; p.timer = rnd.range( 0.5, 4 );

		}

	};

	const next = ( p ) => { if ( p.role === 'follower' ) { release( p ); p.state = 'follow'; } else choose( p ); };
	const hide = ( p, wait ) => { release( p ); p.out = false; p.state = 'inside'; p.timer = wait; p.fade = 0; };
	const comeOut = ( p ) => {

		// out of a door (near the walker, so the streets fill where one is), or in through a gate
		let d = doorNear( player.x, player.y, 12, 55 ) || doorNear( p.x, p.y, 0, 300 );
		if ( p.role === 'lamplighter' && p.goal && p.goal.lamp ) d = doorNear( p.goal.lamp.x, p.goal.lamp.y, 0, 80 ) || d;
		if ( ! d ) { p.timer = 5; return; }
		place( p, d.x, d.y, d.yaw + Math.PI );
		p.out = true; p.state = 'exit'; p.timer = 0; p.from = { x: d.x, y: d.y }; p.door = d; p.fade = 0;
		if ( p.follower && p.follower.state === 'inside' ) { const q = p.follower; place( q, d.x, d.y, d.yaw + Math.PI ); q.out = true; q.fade = 0; q.state = 'follow'; }

	};

	const think = ( p, dt ) => {

		// the weather, for everyone out
		const rain = W.rain;
		const wantUmb = p.hasUmb && rain > p.umbThr && p.sit < 0.1 ? 1 : 0;
		if ( p.arch !== 'lamplighter' ) {

			const ht = wantUmb || p.umb > 0.05 ? 1 : 0;
			p.hold += clamp( ht - p.hold, - dt * 2.5, dt * 2.5 );
			const ut = wantUmb && p.hold > 0.85 ? 1 : 0;
			p.umb += clamp( ut - p.umb, - dt * 1.6, dt * 1.2 );

		}

		p.hunch += ( smooth( 0.15, 0.75, rain ) * ( p.umb > 0.5 ? 0.35 : 1 ) * ( p.sit > 0.5 ? 0 : 1 ) - p.hunch ) * Math.min( 1, dt * 1.5 );
		// head: the walker, or now and then a look about
		if ( ( p.headTimer -= dt ) <= 0 ) {

			const still = p.state !== 'walk' && p.state !== 'follow';
			p.headT = rnd() < ( still ? 0.6 : 0.25 ) ? rnd.range( - 0.9, 0.9 ) * ( still ? 1 : 0.6 ) : 0;
			if ( p.state === 'talk' && p.held && p.held.knot ) {

				// at whoever else is talking
				const o = p.held.knot.slots.filter( ( s ) => s.busy && s.busy !== p );
				if ( o.length ) { const q = rnd.pick( o ).busy; p.headT = clamp( wrap( yawOf( q.x - p.x, q.y - p.y ) - p.yaw ), - 1.1, 1.1 ); }

			}

			p.headTimer = rnd.range( 1.5, 5 );

		}

	};

	const act = ( p, dt ) => {

		const S = p.state;
		const rainOut = W.rain > 0.22;
		if ( S === 'walk' ) {

			// now and then, on the way: the weather may change one's mind (home in a storm, under an awning in rain)
			if ( ( p.think -= dt ) < 0 ) {

				p.think = rnd.range( 2, 6 );
				const g = p.goal ? p.goal.type : '';
				if ( p.role === 'walker' && stormy() && p.stormHome && g !== 'door' && g !== 'gate' ) { choose( p ); return; }
				if ( p.role === 'walker' && wet() && ! p.hasUmb && ! p.follower && g !== 'awning' && g !== 'door' && rnd() < 0.35 ) { choose( p ); return; }

			}

			walk( p, dt ); return;

		}
		p.v = 0; p.speed = 0;
		switch ( S ) {

			case 'idle': if ( ( p.timer -= dt ) <= 0 ) next( p ); break;
			case 'stand': case 'shelter': case 'talk': {

				const h = p.held;
				if ( h ) { moveBy( p, ( h.x - p.x ) * Math.min( 1, dt * 2 ), ( h.y - p.y ) * Math.min( 1, dt * 2 ) ); turnTo( p, h.yaw, dt, 2.5 ); p.speed = 0; }
				p.timer -= dt;
				if ( S === 'shelter' && W.rain > 0.15 ) p.timer = Math.max( p.timer, rnd.range( 1, 4 ) );
				if ( stormy() && p.stormHome && S !== 'shelter' ) p.timer = Math.min( p.timer, rnd.range( 0, 3 ) );
				if ( S === 'talk' && rainOut && ! p.hasUmb ) p.timer = Math.min( p.timer, 2 );
				if ( p.timer <= 0 ) { if ( p.follower && p.follower.state !== 'follow' ) p.follower.state = 'follow'; choose( p ); }
				break;

			}

			case 'sitdown': case 'sit': case 'standup': {

				const s = p.held || ( p.goal && p.goal.spot );
				if ( ! s ) { p.state = 'idle'; p.sit = 0; break; }
				if ( S === 'sitdown' ) {

					p.timer += dt;
					const k = smooth( 0, 1, p.timer / 1.3 );
					p.x = p.from.x + ( s.x - p.from.x ) * k; p.y = p.from.y + ( s.y - p.from.y ) * k;
					turnTo( p, s.yaw, dt, 5 );
					p.sit = smooth( 0.35, 1, p.timer / 1.3 );
					if ( p.timer > 1.3 ) { p.state = 'sit'; p.timer = rnd.range( 25, 110 ); }

				} else if ( S === 'sit' ) {

					p.timer -= dt;
					if ( rainOut || stormy() ) p.timer = Math.min( p.timer, rnd.range( 0, 1.5 ) );
					if ( p.timer <= 0 ) { p.state = 'standup'; p.timer = 0; }

				} else {

					p.timer += dt;
					p.sit = 1 - smooth( 0, 0.7, p.timer / 1.1 );
					const k = smooth( 0.4, 1, p.timer / 1.1 );
					p.x = s.x + ( s.ax - s.x ) * k; p.y = s.y + ( s.ay - s.y ) * k;
					if ( p.timer > 1.1 ) { p.sit = 0; if ( p.leader ) { release( p ); p.state = 'follow'; } else choose( p ); }

				}

				break;

			}

			case 'enter': case 'exit': {

				// through the door: the last metre in (or the first out) while fading
				const d = S === 'enter' ? p.goal.door : p.door;
				p.timer += dt;
				const k = clamp( p.timer / 1.4, 0, 1 );
				const fx = S === 'enter' ? d.ax : d.x, fy = S === 'enter' ? d.ay : d.y, tx = S === 'enter' ? d.x : d.ax, ty = S === 'enter' ? d.y : d.ay;
				const ox = p.x, oy = p.y;
				p.x = fx + ( tx - fx ) * k; p.y = fy + ( ty - fy ) * k;
				p.speed = Math.hypot( p.x - ox, p.y - oy ) / Math.max( dt, 1e-4 );
				turnTo( p, yawOf( tx - fx, ty - fy ), dt, 8 );
				p.fade = S === 'enter' ? 1 - smooth( 0.3, 1, k ) : smooth( 0, 0.7, k );
				if ( k >= 1 ) {

					if ( S === 'enter' ) hide( p, stormy() ? 1e9 : rnd.range( 15, 70 ) );
					else { p.fade = 1; next( p ); }

				}

				break;

			}

			case 'leave': {

				p.timer += dt;
				const g = p.goal.gate;
				moveBy( p, g.ox * 1.2 * dt, g.oy * 1.2 * dt ); p.speed = 1.2;
				p.fade = 1 - smooth( 0, 1.8, p.timer );
				if ( p.timer > 1.8 ) { hide( p, rnd.range( 20, 80 ) ); p.viaGate = g; }
				break;

			}

			case 'inside': {

				if ( p.role === 'follower' ) break; // (comes out with the one it follows)
				p.timer -= dt;
				if ( p.timer > 1e8 && ! stormy() && W.storm < 0.3 && W.rain < 0.75 ) p.timer = rnd.range( 3, 45 );
				if ( p.timer <= 0 && ! stormy() ) {

					if ( p.viaGate && p.viaGate.outer ) {

						// back in through the gate it went out of
						const g = p.viaGate; p.viaGate = null;
						place( p, g.outer.x + g.ox * 2, g.outer.y + g.oy * 2, yawOf( - g.ox, - g.oy ) );
						p.out = true; p.fade = 0; p.state = 'arrive'; p.timer = 0; p.goal = { type: 'in', gate: g };
						const q = p.follower;
						if ( q && ! q.out ) { place( q, p.x + g.oy * 0.62, p.y - g.ox * 0.62, p.yaw ); q.out = true; q.fade = 0; q.state = 'arrive'; q.timer = 0; q.goal = p.goal; }

					} else comeOut( p );

				}

				break;

			}

			case 'arrive': {

				p.timer += dt;
				const g = p.goal.gate;
				moveBy( p, - g.ox * 1.2 * dt, - g.oy * 1.2 * dt ); p.speed = 1.2;
				turnTo( p, yawOf( - g.ox, - g.oy ), dt );
				p.fade = smooth( 0, 1.8, p.timer );
				if ( p.timer > 1.8 ) { p.fade = 1; next( p ); }
				break;

			}

			case 'follow': break;
			case 'post': {

				const h = p.held;
				if ( Math.hypot( h.x - p.x, h.y - p.y ) > 0.05 ) moveBy( p, ( h.x - p.x ) * Math.min( 1, dt * 1.5 ), ( h.y - p.y ) * Math.min( 1, dt * 1.5 ) );
				turnTo( p, h.yaw, dt, 1.5 );
				break;

			}

			case 'tend': {

				// the lamplighter at a lamp: face it, raise the pole to the burner, hold, lower
				const l = p.goal.lamp;
				p.timer += dt;
				turnTo( p, l.yaw, dt, 4 );
				p.pole = smooth( 0.6, 1.8, p.timer ) * ( 1 - smooth( 5.0, 6.2, p.timer ) );
				if ( p.timer > 6.5 ) {

					p.pole = 0;
					if ( stormy() ) { const d = doorNear( p.x, p.y, 0, 60 ); if ( d && pathTo( p, d.node, { x: d.ax, y: d.ay } ) ) { p.goal = { type: 'door', door: d }; break; } }
					p.lamp = ( p.lamp + 1 ) % places.ringLamps.length;
					const n = places.ringLamps[ p.lamp ];
					if ( pathTo( p, n.node, n ) ) p.goal = { type: 'lamp', lamp: n }; else p.timer = 0;

				}

				break;

			}

			case 'pause': {

				p.timer -= dt;
				if ( p.timer <= 0 ) {

					p.beatEnd = p.beatEnd ? 0 : 1;
					pathTo( p, p.beat[ p.beatEnd ? p.beat.length - 1 : 0 ] ); p.goal = { type: 'beat' };

				}

				break;

			}

		}

	};

	// the second of a pair keeps beside the first
	const follow = ( q, dt ) => {

		const p = q.leader;
		if ( ! p.out ) {

			// (the leader went in: in the same door behind)
			if ( q.state === 'follow' && p.goal && p.goal.type === 'door' ) { q.goal = p.goal; q.state = 'enter'; q.timer = 0; q.from = { x: q.x, y: q.y }; }
			else if ( q.state === 'follow' && p.goal && p.goal.type === 'gate' ) { q.goal = p.goal; q.state = 'leave'; q.timer = 0; }
			if ( q.state !== 'follow' ) act( q, dt );
			return;

		}

		if ( q.state === 'sit' && p.state !== 'sit' && p.state !== 'sitdown' ) { q.state = 'standup'; q.timer = 0; }
		if ( q.state !== 'follow' ) {

			act( q, dt );
			if ( q.state === 'idle' ) q.state = 'follow';
			return;

		}

		if ( p.state === 'sitdown' && p.held && p.held.group ) {

			const s = p.held.group.find( ( s ) => s !== p.held && ! s.busy );
			if ( s ) { s.busy = q; q.held = s; q.goal = { type: 'seat', spot: s }; q.state = 'sitdown'; q.timer = 0; q.from = { x: q.x, y: q.y }; q.seatLift = s.h - 0.47 * q.hs; return; }

		}

		if ( p.state === 'enter' || p.state === 'leave' ) { q.goal = p.goal; q.state = p.state; q.timer = 0; q.from = { x: q.x, y: q.y }; return; }
		const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw );
		let tx = p.x + fy * 0.62 * q.side - fx * 0.05, ty = p.y - fx * 0.62 * q.side - fy * 0.05;
		if ( ! gr.walkable( tx, ty, 0.25 ) ) { tx = p.x - fx * 0.75; ty = p.y - fy * 0.75; }
		const dx = tx - q.x, dy = ty - q.y, d = Math.hypot( dx, dy );
		const moving = p.state === 'walk' || p.state === 'arrive' || p.speed > 0.1;
		const v = Math.min( d > 0.04 ? ( moving ? p.speed : 0 ) * 1.05 + d * 1.6 : 0, 3.2 ) * ( q.slow < 1 ? Math.max( q.slow, 0.4 ) : 1 );
		const ox = q.x, oy = q.y;
		if ( d > 1e-3 ) moveBy( q, dx / d * Math.min( v * dt, d ), dy / d * Math.min( v * dt, d ) );
		q.speed = Math.hypot( q.x - ox, q.y - oy ) / Math.max( dt, 1e-4 );
		turnTo( q, q.speed > 0.2 ? yawOf( q.x - ox, q.y - oy ) : p.yaw + ( p.state === 'talk' || p.state === 'stand' ? 0 : 0 ), dt, 5 );
		if ( ! moving && q.headTimer > 1 ) { q.headT = clamp( wrap( yawOf( p.x - q.x, p.y - q.y ) - q.yaw ), - 1, 1 ); }

	};

	// ------------------------------------------------------------------ the frame
	const outArr = new Float32Array( N * 2 );
	const lt = {};
	const camPos = new THREE.Vector3();
	const vp = new THREE.Matrix4();
	let frame = 0, on = L.settings.people !== false, gfade = on ? 1 : 0, first = true;
	const offPeople = L.on( 'people', ( v ) => { on = v; } );
	const arr = fig.ibuf.array;
	const api = { count: 0, positions: outArr, densityAt, update, dispose, people, graph, places, fig, triangles: 0 };

	function densityAt( x, y, r = 10 ) {

		let n = 0;
		for ( let i = 0; i < api.count; i ++ ) { const dx = outArr[ i * 2 ] - x, dy = outArr[ i * 2 + 1 ] - y; if ( dx * dx + dy * dy < r * r ) n ++; }
		return n / ( Math.PI * r * r ) * 100;

	}

	function update( dt, t ) {

		frame ++;
		const cam = eng.camera;
		cam.updateMatrixWorld();
		camPos.setFromMatrixPosition( cam.matrixWorld );
		camTown.x = camPos.x; camTown.y = - camPos.z;
		vp.multiplyMatrices( cam.projectionMatrix, cam.matrixWorldInverse );
		fig.U.prevVP.value.copy( first ? vp : fig.U.curVP.value );
		fig.U.curVP.value.copy( vp );
		fig.U.frame.value = frame % 64; fig.U.time.value = t;
		fig.U.wind.value = ( W.gust || 0 ) * 0.6;
		gfade += clamp( ( on ? 1 : 0 ) - gfade, - dt * 2, dt * 2 );
		fig.mesh.visible = fig.blobs.visible = gfade > 0.001;
		if ( dt <= 0 ) dt = 1 / 60;

		// who is where (for avoiding each other)
		grid.clear();
		for ( const p of people ) { if ( ! p.out ) continue; const k = Math.floor( p.x / GC ) * 4096 + Math.floor( p.y / GC ); ( grid.get( k ) || grid.set( k, [] ).get( k ) ).push( p ); }

		for ( const p of people ) {

			// far from the walker: a coarser step every few frames
			const dc = Math.hypot( p.x - camTown.x, p.y - camTown.y );
			const every = dc > 120 ? 4 : dc > 70 ? 2 : 1;
			p.acc = ( p.acc || 0 ) + dt;
			if ( ( frame + p.id ) % every !== 0 && ! p.fresh ) { p.speedKeep = true; continue; }
			const h = Math.min( p.acc, 0.2 ); p.acc = 0;
			if ( p.frozen ) { const f = p.frozen; p.speed = f.v || 0; if ( f.move ) { const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw ); p.x += fx * f.v * h; p.y += fy * f.v * h; if ( Math.hypot( p.x - f.x, p.y - f.y ) > f.move ) { p.x = f.x; p.y = f.y; p.fresh = true; } } if ( f.v ) stride( p, f.v, h ); else stride( p, 0, h ); if ( f.sit !== undefined ) p.sit = f.sit; if ( f.hy !== undefined ) p.hy = f.hy; for ( const k of [ 'hold', 'umb', 'pole', 'hunch' ] ) if ( f[ k ] !== undefined ) p[ k ] = f[ k ]; continue; }
			if ( p.out ) {

				avoidPlayer( p, h );
				// one another: a little room, and slowing behind someone slower
				p.sep = p.sep || 0; p.crowd = 1;
				if ( p.state === 'walk' ) {

					let push = 0;
					const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw );
					for ( const q of neighbours( p, nb ) ) {

						if ( q === p.follower || q === p.leader ) continue;
						const dx = q.x - p.x, dy = q.y - p.y, d = Math.hypot( dx, dy );
						if ( d > 1.6 || d < 1e-3 ) continue;
						const ahead = ( dx * fx + dy * fy ) / d, lat = ( fx * dy - fy * dx ) / d;
						if ( ahead > 0.3 ) { push += ( lat >= 0 ? 0.5 : - 0.5 ) * ( 1.6 - d ); if ( d < 0.9 ) p.crowd = Math.min( p.crowd, smooth( 0.45, 0.9, d ) ); }

					}

					p.sep += ( clamp( push, - 0.8, 0.8 ) - p.sep ) * Math.min( 1, h * 3 );

				} else p.sep *= 0.9;
				think( p, h );

			}

			if ( p.role === 'follower' ) follow( p, h ); else act( p, h );
			if ( p.out ) {

				// never through the walker
				const rx = p.x - player.x, ry = p.y - player.y, d = Math.hypot( rx, ry );
				if ( d < 0.65 && d > 1e-3 && p.sit < 0.5 && p.state !== 'enter' && p.state !== 'exit' ) moveBy( p, rx / d * ( 0.65 - d ), ry / d * ( 0.65 - d ) );
				// ... nor the walker through someone who could not get out of the way (seated, or with a wall behind)
				if ( L.body && d < 0.7 && p.fade > 0.5 ) {

					const ex = p.x - L.body.x, ey = p.y - L.body.y, e = Math.hypot( ex, ey );
					if ( e < 0.5 && e > 1e-3 ) { nav.move( L.body, - ex / e * ( 0.5 - e ), - ey / e * ( 0.5 - e ) ); player.x = L.body.x; player.y = L.body.y; }

				}
				if ( p.headTimer > 0 && Math.abs( p.headT ) > 0 ) { /* (keeps its target) */ }
				p.hy += ( p.headT - p.hy ) * Math.min( 1, h * 2.5 );
				if ( p.state !== 'enter' && p.state !== 'exit' && p.state !== 'leave' && p.state !== 'arrive' ) stride( p, p.speed, h ); else stride( p, p.speed, h );

			}

		}

		// write the instances of those to be drawn, and the positions of those out
		let n = 0, m = 0, tris = 0;
		for ( const p of people ) {

			if ( ! p.out ) continue;
			outArr[ m * 2 ] = p.x; outArr[ m * 2 + 1 ] = p.y; m ++;
			const d = Math.hypot( p.x - camTown.x, p.y - camTown.y );
			const fade = p.fade * ( 1 - smooth( 80, 94, d ) ) * gfade;
			if ( fade < 0.004 ) { p.fresh = true; continue; }
			// the lanterns' light at the chest (near ones every frame, far ones now and then), eased
			if ( d < 35 || ( frame + p.id ) % 4 === 0 || p.fresh ) {

				// (which lanterns a house does not hide: looked up again every 0.7 m walked)
				if ( ! p.vis || Math.hypot( p.x - p.visX, p.y - p.visY ) > 0.7 ) {

					const near = L.lightsNear( p.x, p.y ), vis = p.vis || ( p.vis = [] );
					vis.length = 0; p.visX = p.x; p.visY = p.y;
					if ( near ) for ( const i of near ) {

						const l = L.lights[ i ], ex = l[ 0 ] - p.x, ey = - l[ 2 ] - p.y;
						if ( ex * ex + ey * ey < ( l[ 6 ] + 1 ) * ( l[ 6 ] + 1 ) && ( ! occlude || gr.sees( p.x, p.y, l[ 0 ], - l[ 2 ] ) ) ) vis.push( i );

					}

				}

				L.lightAt( p.x, p.y, p.z + 1.25 * p.hs, lt, p.vis );
				let r = lt.r, g = lt.g, b = lt.b, dx = lt.dx, dy = lt.dy, dz = lt.dz;
				if ( p.lantern ) {

					// the hand lantern lights its bearer from low on the left
					const fx = Math.sin( p.yaw ), fy = - Math.cos( p.yaw ), lx = - fy, ly = fx;
					const k = 0.55, wl = k / ( 0.2126 * r + 0.7152 * g + 0.0722 * b + k );
					dx = dx * ( 1 - wl ) + ( lx * 0.6 + fx * 0.3 ) * wl; dy = dy * ( 1 - wl ) + ( ly * 0.6 + fy * 0.3 ) * wl; dz = dz * ( 1 - wl ) - 0.5 * wl;
					const dl = Math.hypot( dx, dy, dz ) || 1; dx /= dl; dy /= dl; dz /= dl;
					r += 0.9 * k; g += 0.5 * k; b += 0.17 * k;

				}

				const e = p.fresh ? 1 : Math.min( 1, dt * 8 );
				p.lr += ( r - p.lr ) * e; p.lg += ( g - p.lg ) * e; p.lb += ( b - p.lb ) * e;
				p.ldx += ( dx - p.ldx ) * e; p.ldy += ( dy - p.ldy ) * e; p.ldz += ( dz - p.ldz ) * e;

			}

			if ( p.fresh ) { p.px = p.x; p.py = p.y; p.pz = p.z; p.pyaw = p.yaw; p.pph = p.ph; p.pA = p.A; p.psit = p.sit; p.phy = p.hy; p.fresh = false; }
			const o = n * STRIDE;
			const ll = Math.hypot( p.ldx, p.ldy, p.ldz ) || 1;
			arr[ o + OFF.POS ] = p.x; arr[ o + OFF.POS + 1 ] = p.z; arr[ o + OFF.POS + 2 ] = - p.y; arr[ o + OFF.POS + 3 ] = p.yaw;
			arr[ o + OFF.PREV ] = p.px; arr[ o + OFF.PREV + 1 ] = p.pz; arr[ o + OFF.PREV + 2 ] = - p.py; arr[ o + OFF.PREV + 3 ] = p.yaw - wrap( p.yaw - p.pyaw );
			arr[ o + OFF.ANIM ] = p.ph; arr[ o + OFF.ANIM + 1 ] = p.A; arr[ o + OFF.ANIM + 2 ] = p.sit; arr[ o + OFF.ANIM + 3 ] = p.hy;
			arr[ o + OFF.PANIM ] = p.pph; arr[ o + OFF.PANIM + 1 ] = p.pA; arr[ o + OFF.PANIM + 2 ] = p.psit; arr[ o + OFF.PANIM + 3 ] = p.phy;
			arr[ o + OFF.ANIM2 ] = p.hold; arr[ o + OFF.ANIM2 + 1 ] = p.umb; arr[ o + OFF.ANIM2 + 2 ] = p.hunch; arr[ o + OFF.ANIM2 + 3 ] = p.pole;
			arr[ o + OFF.LIGHT ] = p.lr; arr[ o + OFF.LIGHT + 1 ] = p.lg; arr[ o + OFF.LIGHT + 2 ] = p.lb; arr[ o + OFF.LIGHT + 3 ] = fade;
			arr[ o + OFF.LDIR ] = p.ldx / ll; arr[ o + OFF.LDIR + 1 ] = p.ldz / ll; arr[ o + OFF.LDIR + 2 ] = - p.ldy / ll; arr[ o + OFF.LDIR + 3 ] = p.seatLift;
			arr[ o + OFF.SHAPE ] = p.hs; arr[ o + OFF.SHAPE + 1 ] = p.ws; arr[ o + OFF.SHAPE + 2 ] = p.mask; arr[ o + OFF.SHAPE + 3 ] = p.headK;
			arr[ o + OFF.PAL ] = p.pal[ 0 ]; arr[ o + OFF.PAL + 1 ] = p.pal[ 1 ]; arr[ o + OFF.PAL + 2 ] = p.pal[ 2 ]; arr[ o + OFF.PAL + 3 ] = p.pal[ 3 ];
			p.px = p.x; p.py = p.y; p.pz = p.z; p.pyaw = p.yaw; p.pph = p.ph; p.pA = p.A; p.psit = p.sit; p.phy = p.hy;
			if ( d < 90 ) tris += triCache( p.mask );
			n ++;

		}

		api.count = m;
		api.drawn = n;
		api.triangles = tris;
		fig.setCount( n );
		first = false;

	}

	// checking: stand some of them still, in a pose, somewhere (life.parts.people.freeze([{ arch, x, y, yaw, v, sit, hold, umb, pole }]))
	api.freeze = ( list, solo = false ) => {

		for ( const p of people ) if ( p.frozen ) p.frozen = null;
		const used = new Set();
		if ( solo ) for ( const p of people ) { release( p ); p.out = false; p.state = 'inside'; p.timer = 1e9; p.role = p.role === 'follower' ? 'walker' : p.role; p.leader = p.follower = null; }
		return list.map( ( f ) => {

			const p = people.find( ( q ) => ! used.has( q ) && ( ! f.arch || q.arch === f.arch ) && ( f.lantern === undefined || q.lantern === f.lantern ) && ( f.umbrella === undefined || q.hasUmb === f.umbrella ) );
			if ( ! p ) return null;
			used.add( p ); release( p );
			p.frozen = f; p.out = true; p.fade = 1; p.x = f.x; p.y = f.y; p.z = gr.height( f.x, f.y ) ?? 0; p.yaw = f.yaw || 0; p.state = 'frozen'; p.fresh = true;
			if ( f.seatH !== undefined ) p.seatLift = f.seatH - 0.47 * p.hs;
			if ( f.mask !== undefined ) p.mask = f.mask;
			return p.arch;

		} );

	};
	api.thaw = () => { for ( const p of people ) if ( p.frozen ) { p.frozen = null; p.state = 'idle'; p.timer = 0; } };

	const tc = new Map();
	const triCache = ( mask ) => { let v = tc.get( mask ); if ( v === undefined ) tc.set( mask, v = trianglesOf( fig.data, mask ) ); return v; };

	function dispose() {

		offPeople();
		eng.scene.remove( fig.mesh, fig.blobs );
		fig.dispose();

	}

	console.info( `[people] ${people.length} townsfolk, graph ${graph.live.length} nodes, ${places.window.length} windows, ${places.seat.length} seats, ${places.awning.length} awning places, ${places.door.length} doors, ${places.knot.length} knots, ${places.ringLamps.length} ring lamps, ${graph.wall.length} wall-lane nodes, ${( performance.now() - t0 ).toFixed( 0 )} ms` );
	return api;

}
