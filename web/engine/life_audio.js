// The sound of the town (a part of engine/life.js): placed sound through the Web Audio API.
//
// Nothing here costs anything until the visitor switches sound on (button / key M, or ?sound=1 and a first click):
// no AudioContext, no fetch, update() returns at once. Once on, files are fetched by need (rain when it rains, the
// fountain near a fountain, the waltz near the cafe ...) from web/life/audio/ (see CREDITS.md there).
//
//   bed      the night air in the trees, louder with the wind and its gusts; a gale on top in a storm
//   rain     a hiss in a drizzle, full in a downpour; in a narrow lane closer (walls: short reflections, the eaves
//            drumming), open on the plaza and the avenues. Thunder on 'thunder', duller and quieter far off
//   fx       the four wall fountains, a sign creaking in a gust, an owl or a nightingale far off on clear nights,
//            a door shut somewhere down the street (synthesised here, no file)
//   bell     the tower clock: 'bell' strokes ~2.3 s apart from the tower, late and duller by distance
//   steps    the walker's own on stone (wetter in the rain), and quietly those of the nearest townsfolk
//   crowd    a murmur from the people around (L.parts.people.densityAt), emptied by rain
//   music    a string waltz from the cafe on the plaza, through its wall, within ~35 m, silent in a storm
//
// Mixing: everything goes into one mix -> a gentle compressor -> master gain (volume x fade) -> a brickwall-ish
// limiter -> speakers. Placement is our own model (distance gain, distance low-pass, equal-power pan by the walker's
// yaw, a little darker behind), which keeps every level readable from debug().
//
// Town frame: x east, y north, z up. Yaw 0 looks north; the walker's right is ( cos yaw, sin yaw ).
// Thunder 'az' is read as an angle in the town frame from east towards north: the strike is at ( cos az, sin az ).

const C = 343; // m/s
const clamp = ( v, a, b ) => Math.min( b, Math.max( a, v ) );
const sstep = ( a, b, x ) => { const t = clamp( ( x - a ) / ( b - a ), 0, 1 ); return t * t * ( 3 - 2 * t ); };
const pick = ( a ) => a[ Math.floor( Math.random() * a.length ) ];
const rnd = ( a, b ) => a + Math.random() * ( b - a );

// the files (web/life/audio/), loop points in seconds of the decoded file (they carry 0.5 s pre/post-roll), and the
// level each is mixed at (on top of the file's own loudness: beds/loops -24 LUFS, music -20, one-shots peak-normalised)
const FILES = {
	air: { f: 'bed_gap.m4a', loop: [ 0.5, 28.5 ] }, // night wind in trees, stereo
	gale: { f: 'wind.m4a', loop: [ 0.5, 24.5 ] }, // strong wind in big trees, stereo
	rain: { f: 'rain_open.m4a', loop: [ 0.5, 16.5 ] }, // rain on paving, stereo
	eaves: { f: 'rain_roof.m4a', loop: [ 0.5, 14.5 ] }, // rain drumming on a roof close by, stereo
	fountain: { f: 'fountain_loop.m4a', loop: [ 0.5, 11.5 ] },
	sparse: { f: 'crowd_sparse.m4a', loop: [ 0.5, 15.5 ] },
	murmur: { f: 'crowd_murmur.m4a', loop: [ 0.5, 28.5 ] },
	waltz: { f: 'rosewick_waltz.m4a', loop: [ 0.5, 27.166667 ] },
	thunder1: { f: 'thunder_1.m4a' }, thunder2: { f: 'thunder_2.m4a' },
	bell: { f: 'spire_bell_1.m4a' }, // three strokes 2.4 s apart; we play the last one (from 4.75 s, with its tail)
	step1: { f: 'footstep_stone_1.m4a' }, step2: { f: 'footstep_stone_2.m4a' }, step3: { f: 'footstep_stone_3.m4a' },
	step4: { f: 'footstep_stone_4.m4a' }, step5: { f: 'footstep_stone_5.m4a' },
	creak1: { f: 'creak_1.m4a' }, creak2: { f: 'creak_2.m4a' }, creak3: { f: 'creak_3.m4a' },
	owl1: { f: 'owl_1.m4a' }, owl3: { f: 'owl_3.m4a' }, ngale1: { f: 'nightingale_1.m4a' }, ngale4: { f: 'nightingale_4.m4a' },
};
const STEPS = [ 'step1', 'step2', 'step3', 'step4', 'step5' ];
const BELL_AT = 4.75, BELL_GAP = 2.3;
const MIX = {
	air: 0.32, airWind: 0.35, gale: 0.6, rain: 1.05, hiss: 0.5, eaves: 0.55, fountain: 0.8, crowd: 0.45, waltz: 0.55,
	thunder: 0.5, bell: 0.65, step: 0.42, folkStep: 0.18, creak: 0.35, owl: 0.12, ngale: 0.2, door: 0.4,
};

export async function init( L ) {

	const W = L.weather, P = L.player, city = L.city, spots = city.spots || {};
	const url = ( f ) => `${L.base}/life/audio/${f}`;

	// ------------------------------------------------------------------ where the walker is: how closed in
	// 0 on the plaza / outside the wall / on an avenue, 1 in a 5.5 m lane. From the widest street whose paving one
	// stands on (a junction counts as its widest street).
	const streets = city.streets || [];
	const apothem = ( city.plaza && city.plaza.apothem ) || 27;
	const wallR = ( city.wall && city.wall.radius ) || 108;
	const placeAt = ( x, y ) => {

		const r = Math.hypot( x, y );
		if ( r < apothem - 1 ) return { cls: 'plaza', width: 60, enclosed: 0 };
		if ( r > wallR + 2 ) return { cls: 'outside', width: 80, enclosed: 0 };
		let best = null, bw = 0, near = null, nd = 1e9;
		for ( const s of streets ) {

			const ax = s.a[ 0 ], ay = s.a[ 1 ], ex = s.b[ 0 ] - ax, ey = s.b[ 1 ] - ay;
			const t = clamp( ( ( x - ax ) * ex + ( y - ay ) * ey ) / ( ex * ex + ey * ey || 1 ), 0, 1 );
			const d = Math.hypot( ax + t * ex - x, ay + t * ey - y );
			if ( d < s.width / 2 + 1.5 && s.width > bw ) { best = s; bw = s.width; }
			if ( d - s.width / 2 < nd ) { nd = d - s.width / 2; near = s; }

		}

		const s = best || near;
		if ( ! s ) return { cls: 'open', width: 40, enclosed: 0 };
		let e = sstep( 13, 5.5, s.width ); // lane 1, street 0.68, ring 0.5, avenue/boulevard 0.07
		if ( r < apothem + 4 ) e *= sstep( apothem - 1, apothem + 4, r ); // a street's mouth opens onto the plaza
		return { cls: s.cls, name: s.name, width: s.width, enclosed: e };

	};

	// ------------------------------------------------------------------ state
	let ctx = null, N = null, starting = null, hidden = document.hidden, bytes = 0, fetches = 0;
	const buf = {}, loading = {}, failed = {};
	const loops = {}; // name -> { src, g, f?, pan?, ... }
	const D = { place: { cls: '-', enclosed: 0 }, crowd: 0, density: null, events: { bell: 0, thunder: 0, door: 0, creak: 0, owl: 0, step: 0, folkStep: 0 } };
	let enc = 0; // eased enclosure

	const need = ( k ) => {

		if ( buf[ k ] ) return buf[ k ];
		if ( ! ctx || loading[ k ] || failed[ k ] ) return null;
		fetches ++;
		loading[ k ] = fetch( url( FILES[ k ].f ) ).then( ( r ) => { if ( ! r.ok ) throw new Error( r.status + ' ' + FILES[ k ].f ); return r.arrayBuffer(); } )
			.then( ( ab ) => { bytes += ab.byteLength; return ctx.decodeAudioData( ab ); } )
			.then( ( b ) => { buf[ k ] = b; return b; } )
			.catch( ( e ) => { failed[ k ] = String( e && e.message || e ); console.warn( 'life audio:', k, failed[ k ] ); return null; } )
			.finally( () => { delete loading[ k ]; } );
		return null;

	};
	const want = ( ...ks ) => { for ( const k of ks ) need( k ); };

	// ------------------------------------------------------------------ the graph
	const build = () => {

		ctx = new ( window.AudioContext || window.webkitAudioContext )( { latencyHint: 'playback' } );
		const n = N = {};
		const bus = ( name, to ) => { const g = ctx.createGain(); g.connect( to ); n[ name ] = g; return g; };
		const meter = ( node ) => { const a = ctx.createAnalyser(); a.fftSize = 2048; node.connect( a ); return a; };
		// out: limiter -> destination; master (volume x fade) -> limiter; comp -> master; mix -> comp
		n.limit = ctx.createDynamicsCompressor();
		n.limit.threshold.value = - 3; n.limit.knee.value = 0; n.limit.ratio.value = 20; n.limit.attack.value = 0.002; n.limit.release.value = 0.12;
		n.limit.connect( ctx.destination );
		n.master = ctx.createGain(); n.master.gain.value = 0; n.master.connect( n.limit );
		n.comp = ctx.createDynamicsCompressor();
		n.comp.threshold.value = - 16; n.comp.knee.value = 10; n.comp.ratio.value = 2.5; n.comp.attack.value = 0.02; n.comp.release.value = 0.3;
		n.comp.connect( n.master );
		n.mix = bus( 'mixIn', n.comp );
		for ( const b of [ 'bed', 'rain', 'fx', 'bell', 'steps', 'crowd', 'music', 'thunder' ] ) bus( b, n.mix );
		// the lane's walls: two short reflections, darker, on the rain (and the walker's steps)
		n.walls = ctx.createGain(); n.walls.gain.value = 0;
		const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 3500;
		const dl = ctx.createDelay( 0.1 ), dr = ctx.createDelay( 0.1 ), fb = ctx.createGain();
		dl.delayTime.value = 0.017; dr.delayTime.value = 0.023; fb.gain.value = 0.35;
		const merge = ctx.createChannelMerger( 2 );
		n.walls.connect( lp ); lp.connect( dl ); lp.connect( dr ); dl.connect( fb ); fb.connect( dr ); dr.connect( fb );
		dl.connect( merge, 0, 0 ); dr.connect( merge, 0, 1 ); merge.connect( n.rain );
		n.meters = { master: meter( n.limit ), bed: meter( n.bed ), rain: meter( n.rain ), fx: meter( n.fx ), bell: meter( n.bell ), steps: meter( n.steps ), crowd: meter( n.crowd ), music: meter( n.music ), thunder: meter( n.thunder ) };
		makeSynth();

	};

	// sounds made here rather than fetched: a door shut (latch, the thud of the leaf, the street answering) and the
	// little splash of a wet step
	const makeSynth = () => {

		const sr = ctx.sampleRate;
		let seed = 7;
		const rand = () => { seed = ( seed * 16807 ) % 2147483647; return seed / 2147483647 * 2 - 1; };
		buf.doors = [ 0, 1, 2 ].map( ( v ) => {

			const len = Math.floor( sr * 1.1 ), b = ctx.createBuffer( 1, len, sr ), d = b.getChannelData( 0 );
			const f0 = [ 78, 92, 70 ][ v ], t0 = 0.012;
			let lpn = 0;
			for ( let i = 0; i < len; i ++ ) {

				const t = i / sr;
				let s = 0;
				// the latch: a short bright click, and its rattle a moment later
				if ( t < 0.006 ) s += rand() * 0.35 * ( 1 - t / 0.006 );
				const tr = t - 0.13 - v * 0.02;
				if ( tr > 0 && tr < 0.004 ) s += rand() * 0.15 * ( 1 - tr / 0.004 );
				// the leaf against the frame: a few damped wooden modes and a dull knock of noise
				const u = t - t0;
				if ( u > 0 ) {

					const e = Math.exp( - u / 0.07 );
					s += e * ( 0.55 * Math.sin( 2 * Math.PI * f0 * u ) + 0.3 * Math.sin( 2 * Math.PI * f0 * 2.31 * u + 1 ) * Math.exp( - u / 0.04 ) + 0.18 * Math.sin( 2 * Math.PI * f0 * 4.1 * u + 2 ) * Math.exp( - u / 0.02 ) );
					lpn += ( rand() - lpn ) * 0.08;
					s += lpn * 2.2 * Math.exp( - u / 0.03 );

				}

				d[ i ] = s;

			}

			// the street answering: a few late, darker copies
			for ( const [ dt, g ] of [ [ 0.045, 0.32 ], [ 0.11, 0.2 ], [ 0.19, 0.12 ], [ 0.31, 0.07 ] ] ) {

				const o = Math.floor( dt * sr );
				let y = 0;
				for ( let i = o; i < len; i ++ ) { y += ( d[ i - o ] - y ) * 0.25; d[ i ] += y * g; }

			}

			let pk = 0; for ( let i = 0; i < len; i ++ ) pk = Math.max( pk, Math.abs( d[ i ] ) );
			for ( let i = 0; i < len; i ++ ) d[ i ] *= 0.7 / pk * Math.min( 1, ( len - i ) / ( 0.2 * sr ) );
			return b;

		} );
		// a wet step: a short spray of bright noise
		buf.splash = ( () => {

			const len = Math.floor( sr * 0.09 ), b = ctx.createBuffer( 1, len, sr ), d = b.getChannelData( 0 );
			let y = 0, z = 0;
			for ( let i = 0; i < len; i ++ ) { const t = i / sr, x = rand(); y += ( x - y ) * 0.6; z = x - y; d[ i ] = z * 0.5 * Math.exp( - t / 0.025 ) * Math.min( 1, t / 0.003 ); }
			return b;

		} )();

	};

	// ------------------------------------------------------------------ voices
	// a looped bed: buffer -> (filter) -> gain -> bus. Started at a random point of its loop, faded by its gain.
	const startLoop = ( name, k, to, { filter = null, offset = null } = {} ) => {

		const b = buf[ k ]; if ( ! b ) return null;
		const [ a, e ] = FILES[ k ].loop;
		const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; s.loopStart = a; s.loopEnd = Math.min( e, b.duration );
		const g = ctx.createGain(); g.gain.value = 0;
		let head = s;
		const v = { src: s, g, k };
		if ( filter ) { const f = ctx.createBiquadFilter(); Object.assign( f, { type: filter.type } ); f.frequency.value = filter.f; f.Q.value = filter.q ?? 0.7; if ( filter.gain != null ) f.gain.value = filter.gain; s.connect( f ); head = f; v.f = f; }
		head.connect( g ); g.connect( to );
		const L0 = s.loopEnd - a;
		s.start( 0, a + ( offset == null ? Math.random() * L0 : ( ( offset % L0 ) + L0 ) % L0 ) );
		loops[ name ] = v;
		return v;

	};
	const stopLoop = ( name ) => {

		const v = loops[ name ]; if ( ! v ) return;
		const t = ctx.currentTime;
		v.g.gain.cancelScheduledValues( t ); v.g.gain.setTargetAtTime( 0, t, 0.15 ); v.src.stop( t + 1 );
		v.src.onended = () => { v.src.disconnect(); v.g.disconnect(); if ( v.f ) v.f.disconnect(); if ( v.pan ) v.pan.disconnect(); };
		delete loops[ name ];

	};
	// a loop's level: set it, start it on the first need, stop it once silent a while
	const level = ( name, k, to, gain, tc = 0.4, opts ) => {

		let v = loops[ name ];
		if ( gain > 0.002 ) {

			if ( ! v ) { if ( ! need( k ) ) return null; v = startLoop( name, k, to, opts ); if ( ! v ) return null; }
			v.quiet = 0;

		} else if ( v ) { if ( ( v.quiet = ( v.quiet || 0 ) + 1 ) > 120 ) { stopLoop( name ); return null; } }
		if ( v ) { v.gain = gain; v.g.gain.setTargetAtTime( gain, ctx.currentTime, tc ); }
		return v;

	};

	// placement of a point: distance, pan and a darker tone far away and behind
	const ear = () => [ P.x, P.y, ( P.z || 0 ) + ( P.eye || 1.65 ) ];
	const place = ( x, y, z = 1.5, ref = 2, roll = 1 ) => {

		const [ lx, ly, lz ] = ear();
		const dx = x - lx, dy = y - ly, dz = z - lz, d = Math.max( 0.3, Math.hypot( dx, dy, dz ) );
		const h = Math.hypot( dx, dy ) || 1;
		const rx = Math.cos( P.yaw ), ry = Math.sin( P.yaw ); // right
		const side = ( dx * rx + dy * ry ) / h, front = ( - dx * ry + dy * rx ) / h; // forward = ( -sin, cos )
		const flat = h / d; // a source overhead is centred
		return {
			d, pan: clamp( side * flat * 0.85, - 1, 1 ),
			gain: Math.pow( ref / Math.max( ref, d ), roll ),
			lp: Math.min( 18000, 400 + 20000 * Math.exp( - d / 45 ) ) * ( front < 0 ? 1 - 0.35 * - front : 1 ),
		};

	};
	// a one-shot at a point: buffer -> lowpass -> gain -> pan -> bus
	const shot = ( b, x, y, z, { gain = 1, ref = 2, roll = 1, to = N.fx, rate = 1, when = 0, offset = 0, lp = null, delay = false } = {} ) => {

		if ( ! b ) return null;
		const p = place( x, y, z, ref, roll );
		const s = ctx.createBufferSource(); s.buffer = b; s.playbackRate.value = rate;
		const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = lp ?? p.lp; f.Q.value = 0.5;
		const g = ctx.createGain(); g.gain.value = gain * p.gain;
		const pn = ctx.createStereoPanner(); pn.pan.value = p.pan;
		s.connect( f ); f.connect( g ); g.connect( pn ); pn.connect( to );
		const t = Math.max( ctx.currentTime, when || ctx.currentTime ) + ( delay ? p.d / C : 0 );
		s.start( t, offset );
		s.onended = () => { s.disconnect(); f.disconnect(); g.disconnect(); pn.disconnect(); };
		return { p, g, t };

	};

	// ------------------------------------------------------------------ events
	const offs = [];
	offs.push( L.on( 'thunder', ( { dist = 1000, az = 0 } = {} ) => {

		if ( ! running() ) return;
		const k = Math.random() < 0.5 ? 'thunder1' : 'thunder2';
		const b = buf[ k ] || buf.thunder1 || buf.thunder2;
		if ( ! b ) { want( 'thunder1', 'thunder2' ); return; }
		const s = ctx.createBufferSource(); s.buffer = b; s.playbackRate.value = rnd( 0.85, 1.1 );
		const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 220 + 3800 * Math.exp( - dist / 500 ); f.Q.value = 0.4;
		const g = ctx.createGain(); g.gain.value = MIX.thunder * clamp( 600 / dist, 0.22, 1 );
		const sx = Math.cos( az ), sy = Math.sin( az );
		const pn = ctx.createStereoPanner(); pn.pan.value = clamp( sx * Math.cos( P.yaw ) + sy * Math.sin( P.yaw ), - 1, 1 ) * 0.6;
		s.connect( f ); f.connect( g ); g.connect( pn ); pn.connect( N.thunder );
		s.start(); s.onended = () => { s.disconnect(); f.disconnect(); g.disconnect(); pn.disconnect(); };
		D.events.thunder ++; D.lastThunder = { dist, az, gain: g.gain.value, lp: f.frequency.value, pan: pn.pan.value };

	} ) );
	offs.push( L.on( 'lightning', () => { if ( running() ) want( 'thunder1', 'thunder2' ); } ) );
	offs.push( L.on( 'bell', ( { pos = [ 0, 0, 26 ], strokes = 1 } = {} ) => {

		if ( ! running() ) return;
		const b = need( 'bell' );
		if ( ! b ) { if ( loading.bell ) loading.bell.then( ( bb ) => bb && strike( bb, pos, strokes ) ); return; }
		strike( b, pos, strokes );

	} ) );
	const strike = ( b, pos, strokes ) => {

		const t0 = ctx.currentTime + 0.05;
		let last = null;
		for ( let i = 0; i < clamp( strokes | 0, 1, 12 ); i ++ ) {

			// heard all over town: a gentle roll-off (half the level per ~3x the distance), late and darker by distance
			last = shot( b, pos[ 0 ], pos[ 1 ], pos[ 2 ], { gain: MIX.bell, ref: 20, roll: 0.6, to: N.bell, when: t0 + i * BELL_GAP, offset: BELL_AT, delay: true } );
		}

		if ( last ) { D.events.bell ++; D.lastBell = { strokes, dist: last.p.d, delay: last.p.d / C, gain: MIX.bell * last.p.gain, lp: Math.round( last.p.lp ), pan: last.p.pan }; }

	};

	// ------------------------------------------------------------------ switching on and off
	const running = () => ctx && ctx.state === 'running' && L.settings.sound;
	let fadeTo = 0, lastVol = null;
	const volume = () => clamp( L.settings.volume ?? 0.8, 0, 1 );
	const fade = ( on, tc ) => { if ( ! ctx ) return; const t = ctx.currentTime; fadeTo = on ? 1 : 0; N.master.gain.cancelScheduledValues( t ); N.master.gain.setValueAtTime( N.master.gain.value, t ); N.master.gain.setTargetAtTime( on ? ( lastVol = volume() ) : 0, t, tc ); };
	const start = () => {

		if ( ! L.settings.sound || hidden ) return;
		if ( ! ctx ) {

			// (made on a gesture: a context made before one would only warn and wait; gesture() comes back here)
			const ua = navigator.userActivation;
			if ( ua && ! ua.isActive && ! ua.hasBeenActive ) return;
			build();
			want( 'air', ...STEPS, 'bell' );

		}

		if ( ctx.state !== 'running' ) {

			starting = ctx.resume().then( () => { if ( L.settings.sound ) fade( true, 0.5 ); } ).catch( () => {} );

		} else fade( true, 0.5 ); // (time constant 0.5 s: ~95 % in 1.5 s)

	};
	const stop = () => {

		if ( ! ctx ) return;
		fade( false, 0.15 );
		const c = ctx;
		setTimeout( () => { if ( ! L.settings.sound || hidden ) c.suspend().catch( () => {} ); }, 700 );

	};
	offs.push( L.on( 'sound', ( on ) => { if ( on ) start(); else stop(); } ) );
	// a context can only start on a gesture: try on the first ones after sound is on
	const gesture = () => { if ( L.settings.sound && ( ! ctx || ctx.state !== 'running' ) ) start(); };
	addEventListener( 'pointerdown', gesture, true );
	addEventListener( 'keydown', gesture, true );
	const vis = () => {

		hidden = document.hidden;
		if ( ! ctx ) { if ( ! hidden ) gesture(); return; }
		if ( hidden ) { N.master.gain.setTargetAtTime( 0, ctx.currentTime, 0.05 ); setTimeout( () => { if ( hidden ) ctx.suspend().catch( () => {} ); }, 250 ); } else if ( L.settings.sound ) start();

	};
	document.addEventListener( 'visibilitychange', vis );
	if ( L.settings.sound ) start(); // (may stay suspended until the first click: gesture() resumes it)

	// ------------------------------------------------------------------ once a frame
	let tick = 0, dist = 0, stepSide = 1, lastX = NaN, lastY = NaN;
	let creakIn = 3, birdIn = rnd( 25, 70 ), doorIn = rnd( 12, 30 );
	const folk = new Map(); // townsfolk index -> { x, y, d (distance walked since the last step) }
	const fountains = spots.fountain || [], signs = spots.sign || [], trees = spots.tree || [];
	const doorsAt = [ ...( spots.house || [] ), ...( spots.shop || [] ), ...( spots.hotel || [] ), ...( spots.cafe || [] ) ];
	const cafe = spots.cafe && spots.cafe[ 0 ];
	const tower = spots.tower && spots.tower[ 0 ];

	const update = ( dt, t ) => {

		if ( ! running() || dt <= 0 ) return;
		const now = ctx.currentTime;
		if ( fadeTo && volume() !== lastVol ) N.master.gain.setTargetAtTime( lastVol = volume(), now, 0.3 ); // (the volume changed)
		const rain = W.rain || 0, wind = W.wind || 0, gust = W.gust || 0, storm = W.storm || 0;

		// ---- the walker's own steps (every frame: their timing matters)
		{

			const v = P.speed || 0;
			const jump = isFinite( lastX ) ? Math.hypot( P.x - lastX, P.y - lastY ) : 0;
			lastX = P.x; lastY = P.y;
			if ( v < 0.35 || jump > 4 ) dist = 0.9; // standing (or set down elsewhere): the next step comes soon after starting
			else {

				const stride = v > 2.6 ? 1.9 + 0.12 * ( v - 2.6 ) : 1.5; // one step every 1.5 m walking, further apart running (the page walks fast: at a true stride it pattered)
				dist += jump;
				if ( dist >= stride ) {

					dist -= stride;
					const b = buf[ pick( STEPS ) ];
					if ( b ) {

						stepSide = - stepSide;
						const wet = clamp( ( W.wet || 0 ) * 0.4 + rain * 0.6, 0, 1 );
						const road = L.nav && L.nav.groundAt ? L.nav.groundAt( P.x, P.y, P.z ) < - 0.06 : false; // carriageway setts
						const loud = MIX.step * rnd( 0.8, 1.05 ) * ( v > 2.6 ? 1.35 : 1 ) * ( 1 + 0.25 * wet );
						const [ lx, ly ] = [ P.x + Math.cos( P.yaw ) * 0.15 * stepSide, P.y + Math.sin( P.yaw ) * 0.15 * stepSide ];
						shot( b, lx, ly, ( P.z || 0 ), { gain: loud, ref: 2, to: N.steps, rate: rnd( 0.92, 1.06 ) * ( road ? 0.92 : 1 ), lp: road ? 5000 : 12000 } );
						if ( wet > 0.15 && buf.splash ) shot( buf.splash, lx, ly, ( P.z || 0 ), { gain: 0.5 * MIX.step * wet, ref: 2, to: N.steps, rate: rnd( 0.8, 1.2 ), lp: 9000 } );
						D.events.step ++;

					}

				}

			}

		}

		// ---- the rest at ~15 Hz
		if ( ( tick -= dt ) > 0 ) return;
		const step = 1 / 15 - Math.min( 0, tick ); tick = 1 / 15;
		const pl = D.place = placeAt( P.x, P.y );
		enc += ( pl.enclosed - enc ) * Math.min( 1, step * 1.5 );
		D.enclosed = enc;

		// bed: the night air, more with the wind and its gusts; a gale on top as the wind rises; less of both in a lane
		const shelter = 1 - 0.35 * enc;
		level( 'air', 'air', N.bed, ( MIX.air + MIX.airWind * wind + 0.25 * gust ) * shelter, 0.8 );
		level( 'gale', 'gale', N.bed, MIX.gale * sstep( 0.3, 0.9, wind ) * ( 0.55 + 0.6 * gust ) * shelter, 0.8 );

		// rain: a hiss in a drizzle, full in a downpour; in a lane the eaves drum close by and the walls answer
		{

			const full = MIX.rain * sstep( 0.25, 1, rain ) * ( 1 - 0.3 * enc );
			const hiss = MIX.hiss * sstep( 0.0, 0.3, rain ) * ( 1 - 0.6 * sstep( 0.4, 1, rain ) );
			const eav = MIX.eaves * sstep( 0.2, 0.9, rain ) * ( 0.15 + 0.85 * enc );
			const r1 = level( 'rain', 'rain', N.rain, full, 0.5, { filter: { type: 'lowpass', f: 16000, q: 0.5 } } );
			if ( r1 && r1.f ) r1.f.frequency.setTargetAtTime( 16000 - 9000 * enc, now, 0.5 );
			level( 'hiss', 'rain', N.rain, hiss, 0.5, { filter: { type: 'highpass', f: 2500, q: 0.6 } } );
			level( 'eaves', 'eaves', N.rain, eav, 0.5, { filter: { type: 'lowpass', f: 6000, q: 0.5 } } );
			// the walls: the rain and the eaves sent to the lane's reflections
			for ( const k of [ 'rain', 'eaves' ] ) { const v = loops[ k ]; if ( v && ! v.send ) { v.send = ctx.createGain(); v.g.connect( v.send ); v.send.connect( N.walls ); } }
			N.walls.gain.setTargetAtTime( 0.55 * enc, now, 0.5 );
			if ( rain > 0.02 || W.kind === 'drizzle' || W.kind === 'rain' || W.kind === 'storm' ) want( 'rain', 'eaves' );
			if ( storm > 0.05 || W.kind === 'storm' ) want( 'thunder1', 'thunder2' );
			if ( wind > 0.3 ) want( 'gale' );

		}

		// fountains: the nearest few within earshot (a wall fountain, its basin a metre up)
		for ( let i = 0; i < fountains.length; i ++ ) {

			const fp = fountains[ i ].pos, name = 'fountain' + i;
			const p = place( fp[ 0 ], fp[ 1 ], 0.9, 2, 1 );
			const g = p.d < 70 ? MIX.fountain * p.gain * sstep( 70, 55, p.d ) : 0;
			if ( p.d < 90 ) need( 'fountain' );
			let v = loops[ name ];
			if ( g > 0.001 && ! v && buf.fountain ) {

				v = startLoop( name, 'fountain', N.fx, { filter: { type: 'lowpass', f: p.lp } } );
				v.pan = ctx.createStereoPanner(); v.g.disconnect(); v.g.connect( v.pan ); v.pan.connect( N.fx );

			}

			if ( v ) {

				if ( g <= 0.001 && p.d > 75 ) { stopLoop( name ); continue; }
				v.gain = g; v.d = p.d;
				v.g.gain.setTargetAtTime( g, now, 0.1 ); v.f.frequency.setTargetAtTime( p.lp, now, 0.1 ); v.pan.pan.setTargetAtTime( p.pan, now, 0.05 );

			}

		}

		// people: a murmur by how many are about (L.parts.people, looked up each time); without them a faint one on
		// the plaza. Rain empties the streets and covers what is left.
		{

			const ppl = L.parts.people;
			let dens = null;
			if ( ppl && typeof ppl.densityAt === 'function' ) { try { dens = + ppl.densityAt( P.x, P.y, 25 ) || 0; } catch ( e ) { dens = null; } }
			D.density = dens;
			const dry = 1 - 0.75 * sstep( 0.1, 0.8, rain );
			let gs, gm;
			if ( dens == null ) { const pz = sstep( apothem + 15, apothem - 8, Math.hypot( P.x, P.y ) ); gs = 0.35 * pz; gm = 0; } else { gs = sstep( 0.03, 0.4, dens ) * ( 1 - 0.5 * sstep( 0.8, 2, dens ) ); gm = sstep( 0.5, 2, dens ); }
			gs *= MIX.crowd * dry * ( 1 - 0.3 * enc ); gm *= MIX.crowd * dry;
			D.crowd = gs + gm;
			level( 'sparse', 'sparse', N.crowd, gs, 1.2, { filter: { type: 'lowpass', f: 7000, q: 0.5 } } );
			level( 'murmur', 'murmur', N.crowd, gm, 1.2, { filter: { type: 'lowpass', f: 6000, q: 0.5 } } );

			// the nearest townsfolk's steps (quietly; at most four, within 12 m)
			const pos = ppl && ppl.positions;
			if ( pos && pos.length >= 2 && buf.step1 ) {

				const near = [];
				const n = Math.min( ppl.count ?? pos.length / 2, pos.length / 2 );
				for ( let i = 0; i < n; i ++ ) {

					const dx = pos[ 2 * i ] - P.x, dy = pos[ 2 * i + 1 ] - P.y, d2 = dx * dx + dy * dy;
					if ( d2 < 144 ) near.push( [ d2, i ] );

				}

				near.sort( ( a, b ) => a[ 0 ] - b[ 0 ] );
				const keep = new Set();
				for ( const [ , i ] of near.slice( 0, 4 ) ) {

					keep.add( i );
					const x = pos[ 2 * i ], y = pos[ 2 * i + 1 ];
					let f = folk.get( i );
					if ( ! f ) { folk.set( i, f = { x, y, d: Math.random() * 0.7 } ); continue; }
					const m = Math.hypot( x - f.x, y - f.y ); f.x = x; f.y = y;
					if ( m > 3 || m / step < 0.3 ) continue; // standing, or a jump
					if ( ( f.d += m ) >= 0.7 ) {

						f.d -= 0.7;
						shot( buf[ pick( STEPS ) ], x, y, 0, { gain: MIX.folkStep * ( 1 - 0.5 * rain ), ref: 2, to: N.steps, rate: rnd( 0.95, 1.15 ) } );
						D.events.folkStep ++;

					}

				}

				for ( const i of folk.keys() ) if ( ! keep.has( i ) ) folk.delete( i );

			}

		}

		// a sign creaking on its hooks in a gust (the nearest within 25 m)
		if ( wind > 0.2 ) want( 'creak1', 'creak2', 'creak3' );
		if ( ( creakIn -= step ) <= 0 ) {

			creakIn = rnd( 2, 6 );
			if ( gust > 0.3 && Math.random() < gust ) {

				let best = null, bd = 25;
				for ( const s of signs ) { const d = Math.hypot( s.pos[ 0 ] - P.x, s.pos[ 1 ] - P.y ); if ( d < bd && Math.random() < 0.7 ) { bd = d; best = s; } }
				const b = buf[ pick( [ 'creak1', 'creak2', 'creak3' ] ) ];
				if ( best && b ) { shot( b, best.pos[ 0 ], best.pos[ 1 ], best.pos[ 2 ] || 3, { gain: MIX.creak * ( 0.6 + 0.6 * gust ), ref: 3, rate: rnd( 0.8, 1.1 ) } ); D.events.creak ++; }

			}

		}

		// an owl or a nightingale from a tree far off, now and then on a clear still night
		const clear = rain < 0.03 && storm < 0.05 && wind < 0.35;
		if ( clear ) want( 'owl1', 'owl3', 'ngale1', 'ngale4' );
		if ( ( birdIn -= step ) <= 0 ) {

			birdIn = rnd( 45, 120 );
			if ( clear && trees.length ) {

				const far = trees.filter( ( s ) => { const d = Math.hypot( s.pos[ 0 ] - P.x, s.pos[ 1 ] - P.y ); return d > 35 && d < 110; } );
				const tr = far.length ? pick( far ) : null;
				const owl = Math.random() < 0.65, b = buf[ owl ? pick( [ 'owl1', 'owl3' ] ) : pick( [ 'ngale1', 'ngale4' ] ) ];
				if ( tr && b ) { shot( b, tr.pos[ 0 ], tr.pos[ 1 ], 8, { gain: owl ? MIX.owl : MIX.ngale, ref: 10, rate: owl ? rnd( 0.95, 1.03 ) : 1 } ); D.events.owl ++; }

			}

		}

		// a door shut somewhere down the street (15-60 m off), fewer in a storm
		if ( ( doorIn -= step ) <= 0 ) {

			doorIn = rnd( 18, 50 ) * ( 1 + storm );
			const cand = doorsAt.filter( ( s ) => { const d = Math.hypot( s.pos[ 0 ] - P.x, s.pos[ 1 ] - P.y ); return d > 15 && d < 60; } );
			if ( cand.length && buf.doors ) { const s = pick( cand ), f = s.face || [ 0, 0 ]; shot( pick( buf.doors ), s.pos[ 0 ] + f[ 0 ], s.pos[ 1 ] + f[ 1 ], 1.2, { gain: MIX.door * ( 1 - 0.4 * rain ), ref: 4, rate: rnd( 0.9, 1.08 ) } ); D.events.door ++; }

		}

		// the waltz from the cafe: through its wall (low-passed; brighter at the door), within ~35 m, gone in a storm
		if ( cafe ) {

			const fx = cafe.pos[ 0 ] + ( cafe.face ? cafe.face[ 0 ] : 0 ) * 2, fy = cafe.pos[ 1 ] + ( cafe.face ? cafe.face[ 1 ] : 0 ) * 2;
			const p = place( fx, fy, 1.6, 4, 1 );
			if ( p.d < 50 ) need( 'waltz' );
			const g = MIX.waltz * p.gain * sstep( 36, 26, p.d ) * ( 1 - sstep( 0.2, 0.7, storm ) ) * ( 1 - 0.4 * sstep( 0.4, 1, rain ) );
			// (started where the band is: the same point of the piece whenever one comes back)
			const v = level( 'waltz', 'waltz', N.music, g, 0.6, { filter: { type: 'lowpass', f: 900, q: 0.6 }, offset: now } );
			if ( v ) {

				if ( ! v.pan ) { v.pan = ctx.createStereoPanner(); v.g.disconnect(); v.g.connect( v.pan ); v.pan.connect( N.music ); }
				v.d = p.d;
				v.f.frequency.setTargetAtTime( 700 + 2300 * sstep( 14, 3, p.d ), now, 0.3 );
				v.pan.pan.setTargetAtTime( p.pan * 0.7, now, 0.1 );

			}

		}

		if ( tower ) D.tower = Math.hypot( tower.pos[ 0 ] - P.x, tower.pos[ 1 ] - P.y );

	};

	// ------------------------------------------------------------------ measuring (no ears here): levels by bus
	const rms = ( a ) => { const d = new Float32Array( a.fftSize ); a.getFloatTimeDomainData( d ); let s = 0, p = 0; for ( const x of d ) { s += x * x; p = Math.max( p, Math.abs( x ) ); } return [ s / d.length, p ]; };
	const db = ( x ) => x > 1e-12 ? + ( 10 * Math.log10( x ) ).toFixed( 1 ) : - 120;
	const debug = () => ( {
		state: ctx ? ctx.state : 'none', sound: L.settings.sound, volume: volume(), master: N ? + N.master.gain.value.toFixed( 3 ) : 0,
		loaded: Object.fromEntries( Object.keys( buf ).filter( ( k ) => FILES[ k ] ).map( ( k ) => [ k, + buf[ k ].duration.toFixed( 3 ) ] ) ), loading: Object.keys( loading ), failed, fetches, bytes,
		loops: Object.fromEntries( Object.entries( loops ).map( ( [ k, v ] ) => [ k, { gain: + ( v.gain || 0 ).toFixed( 4 ), d: v.d != null ? + v.d.toFixed( 1 ) : undefined, pan: v.pan ? + v.pan.pan.value.toFixed( 2 ) : undefined, lp: v.f ? Math.round( v.f.frequency.value ) : undefined } ] ) ),
		place: D.place, enclosed: + ( D.enclosed || 0 ).toFixed( 2 ), crowd: + D.crowd.toFixed( 3 ), density: D.density, events: D.events, lastBell: D.lastBell, lastThunder: D.lastThunder,
		player: { x: + P.x.toFixed( 1 ), y: + P.y.toFixed( 1 ), yaw: + P.yaw.toFixed( 2 ), speed: + ( P.speed || 0 ).toFixed( 2 ) },
		weather: { kind: W.kind, rain: + W.rain.toFixed( 2 ), wind: + W.wind.toFixed( 2 ), gust: + W.gust.toFixed( 2 ), storm: + W.storm.toFixed( 2 ) },
		levels: N ? Object.fromEntries( Object.entries( N.meters ).map( ( [ k, a ] ) => { const [ m, p ] = rms( a ); return [ k, { rms: db( m ), peak: db( p * p ) } ]; } ) ) : null,
	} );
	// measure( seconds, [ buses split left/right ] ): mean-square RMS and peak (dBFS) per bus over a stretch (an analyser
	// hears a stereo bus as its mono mix), and for the master and the named buses each channel, their power sum
	// ('sum', ~ the loudness of the pair before K-weighting) and the balance (dB, > 0: louder on the left)
	const measure = ( sec = 3, split = [] ) => new Promise( ( res ) => {

		if ( ! N ) return res( null );
		const acc = {}, meters = { ...N.meters }, undo = [];
		for ( const k of [ 'master', ...split ] ) {

			const node = k === 'master' ? N.limit : N[ k ];
			const sp = ctx.createChannelSplitter( 2 ), al = ctx.createAnalyser(), ar = ctx.createAnalyser();
			al.fftSize = ar.fftSize = 2048; node.connect( sp ); sp.connect( al, 0 ); sp.connect( ar, 1 );
			meters[ k + 'L' ] = al; meters[ k + 'R' ] = ar; undo.push( () => node.disconnect( sp ) );

		}

		// and for the split buses the spectral centroid (Hz, power-weighted): how bright they are
		const fd = new Float32Array( 1024 ), cen = {};
		const iv = setInterval( () => {

			for ( const [ k, a ] of Object.entries( meters ) ) { const [ m, p ] = rms( a ); const o = acc[ k ] || ( acc[ k ] = { s: 0, n: 0, p: 0 } ); o.s += m; o.n ++; o.p = Math.max( o.p, p ); }
			for ( const k of split ) {

				N.meters[ k ].getFloatFrequencyData( fd );
				const c = cen[ k ] || ( cen[ k ] = { w: 0, f: 0 } ), hz = ctx.sampleRate / 2048;
				for ( let i = 1; i < fd.length; i ++ ) { const w = Math.pow( 10, fd[ i ] / 10 ); c.w += w; c.f += w * i * hz; }

			}

		}, 46 );
		setTimeout( () => {

			clearInterval( iv ); for ( const u of undo ) u();
			const out = Object.fromEntries( Object.entries( acc ).map( ( [ k, o ] ) => [ k, { rms: db( o.s / o.n ), peak: db( o.p * o.p ) } ] ) );
			for ( const k of [ 'master', ...split ] ) {

				const l = acc[ k + 'L' ], r = acc[ k + 'R' ];
				out[ k ].sum = db( ( l.s + r.s ) / l.n ); out[ k ].balance = + ( out[ k + 'L' ].rms - out[ k + 'R' ].rms ).toFixed( 1 );
				out[ k ].peak = Math.max( out[ k + 'L' ].peak, out[ k + 'R' ].peak );
				delete out[ k + 'L' ]; delete out[ k + 'R' ];
				if ( cen[ k ] && cen[ k ].w > 0 ) out[ k ].centroid = Math.round( cen[ k ].f / cen[ k ].w );

			}

			res( out );

		}, sec * 1000 );

	} );

	return {
		update,
		debug, measure, placeAt,
		// (measuring) poke( 'bird' | 'door' | 'creak' ): the next one now, if the night allows it
		poke( k ) { if ( k === 'bird' ) birdIn = 0; else if ( k === 'door' ) doorIn = 0; else if ( k === 'creak' ) creakIn = 0; },
		get ctx() { return ctx; },
		dispose() {

			for ( const o of offs ) o();
			removeEventListener( 'pointerdown', gesture, true ); removeEventListener( 'keydown', gesture, true );
			document.removeEventListener( 'visibilitychange', vis );
			if ( ctx ) ctx.close().catch( () => {} );
			ctx = null;

		},
	};

}
