// The life layer of the baked walk page: weather, townsfolk, small things that move, and sound.
//
// The baked town is a still picture one walks through: every lantern is folded into vertex colours, nothing is lit
// at run time. Everything here is drawn on top of that and has to light itself, so this core gives each part the
// same few things to work from, and the parts never talk to the bake directly:
//
//   L.city        web/life/<town>.json (city/life.py): streets, junctions, plaza, spots (benches, lamps, shops ...),
//                 in the TOWN frame (x east, y north, z up)
//   L.toWorld()   town frame -> three's ( x, z, -y )
//   L.lightAt()   what the baked lanterns send to a point: colour and the direction it mostly comes from
//   L.weather     one eased weather state everybody reads (rain, wind, mist, storm, flash) and the events around it
//   L.player      where the walker is and how fast (town frame)
//   L.on / L.emit a small event bus ('thunder', 'bell', 'step', 'weather' ...): the sound part listens, others tell
//   L.settings    what the visitor chose (kept in localStorage), L.budget what this tier can afford
//
// Parts: life_weather.js (rain, splashes, mist, lightning, moths, birds), life_people.js (the townsfolk),
// life_audio.js (placed sound). Each exports `async function init( L )` and returns { update( dt, t ), dispose?() }.
// A part that fails to start is left out with a warning; the town walks on without it.
//
// ?life=0: none of it. ?life=weather,people (a list): only those parts. ?weather=clear|mist|rain|storm holds a weather.
// ?people=N: that many townsfolk. ?sound=1: sound on from the first click.

import * as THREE from 'three';

const PARTS = [ 'weather', 'people', 'audio' ];

// what a tier can afford: townsfolk, rain streaks, splashes, moths
const BUDGET = {
	phone: { people: 48, drops: 1400, splashes: 90, moths: 40, birds: 6 },
	low: { people: 90, drops: 2600, splashes: 160, moths: 80, birds: 8 },
	medium: { people: 150, drops: 4500, splashes: 260, moths: 140, birds: 12 },
	high: { people: 220, drops: 7000, splashes: 400, moths: 200, birds: 14 },
};

// the weathers: what each settles at. rain 0..1 (0.35 drizzle, 1 downpour), wind 0..1, mist 0..1, storm 0..1
// (lightning and thunder), and how long it stays (s) when the weather changes by itself
export const WEATHERS = {
	clear: { rain: 0, wind: 0.15, mist: 0.0, storm: 0, stay: 150 },
	mist: { rain: 0, wind: 0.05, mist: 1.0, storm: 0, stay: 120 },
	drizzle: { rain: 0.35, wind: 0.2, mist: 0.35, storm: 0, stay: 120 },
	rain: { rain: 0.8, wind: 0.4, mist: 0.2, storm: 0, stay: 180 },
	storm: { rain: 1.0, wind: 0.85, mist: 0.15, storm: 1, stay: 120 },
};
// the round it goes when left alone: it opens on a light rain (the paving of the bake is wet: it has just rained)
const ROUND = [ 'drizzle', 'rain', 'clear', 'mist', 'clear', 'rain', 'storm', 'drizzle', 'clear' ];
const EASE = 14; // seconds a weather takes to become the next

const KEY = 'lc.life.v1';

export async function initLife( { eng, town, bake, base = '..', townId = 'city', tier = 'high', start = null, capture = false } ) {

	const Q = new URLSearchParams( location.search );
	const ask = Q.get( 'life' );
	if ( ask === '0' || ( capture && ! ask ) ) return null;
	// in the hand (a phone, as lite.js tells one: a coarse pointer and a short side under 600 px; ?hand=0|1): every tier
	// is what a phone opens (High by default), and its processor is a quarter of a desk's: a smaller crowd, less rain
	const hand = Q.has( 'hand' ) ? Q.get( 'hand' ) === '1' : matchMedia( '(pointer: coarse)' ).matches && Math.min( screen.width, screen.height ) < 600;
	let city = null;
	try {

		const r = await fetch( `${base}/life/${townId}.json` );
		if ( r.ok ) city = await r.json();

	} catch ( e ) { /* no life data for this town */ }
	if ( ! city ) return null;

	const saved = ( () => { try { return JSON.parse( localStorage.getItem( KEY ) ) || {}; } catch ( e ) { return {}; } } )();
	const settings = Object.assign( { sound: false, volume: 0.8, weather: 'auto', people: true }, saved );
	if ( Q.get( 'sound' ) === '1' ) settings.sound = true;
	const save = () => { try { localStorage.setItem( KEY, JSON.stringify( settings ) ); } catch ( e ) { /* private mode */ } };

	const handlers = new Map();
	const L = {
		THREE, eng, town, bake, nav: town.nav, city, tier, base,
		budget: { ...( BUDGET[ hand ? ( tier === 'high' || tier === 'medium' ? 'low' : 'phone' ) : tier ] || BUDGET.low ) },
		settings, save,
		reduceMotion: matchMedia( '(prefers-reduced-motion: reduce)' ).matches,
		time: 0,
		// the walker, town frame; speed in m/s over the ground, yaw as the page keeps it (0 = looking north, +y)
		player: { x: start ? start[ 0 ] : 0, y: start ? start[ 1 ] : 0, z: 0, yaw: 0, speed: 0, eye: 1.65 },
		parts: {},
		warnings: [],

		toWorld( x, y, z, out = new THREE.Vector3() ) { return out.set( x, z, - y ); },

		on( name, fn ) { ( handlers.get( name ) || handlers.set( name, [] ).get( name ) ).push( fn ); return () => { const a = handlers.get( name ); a.splice( a.indexOf( fn ), 1 ); }; },
		emit( name, data ) { for ( const fn of handlers.get( name ) || [] ) try { fn( data ); } catch ( e ) { console.warn( 'life:', name, e ); } },
	};
	if ( Q.has( 'people' ) && isFinite( + Q.get( 'people' ) ) ) L.budget.people = Math.max( 0, Math.min( 600, + Q.get( 'people' ) ) );

	// ------------------------------------------------------------------ the baked lanterns, as light on a point
	// bake.lights rows: [ x, y, z (three's frame), r, g, b, range, share sent upwards ]. A lantern gives
	// rgb * w^2 / d^2 with w = 1 - ( d / range )^4, as the bake's own glints take it. Kept in a grid of 8 m cells.
	{

		const src = bake.lights || [], G = 8, cells = new Map();
		let reach = 0;
		for ( const l of src ) reach = Math.max( reach, l[ 6 ] || 0 );
		const R = Math.min( reach, 20 ); // (what reaches further than 20 m is under the ambient on a figure)
		for ( let i = 0; i < src.length; i ++ ) {

			const l = src[ i ], r = Math.min( l[ 6 ] || 0, R );
			for ( let cx = Math.floor( ( l[ 0 ] - r ) / G ); cx <= Math.floor( ( l[ 0 ] + r ) / G ); cx ++ ) for ( let cz = Math.floor( ( l[ 2 ] - r ) / G ); cz <= Math.floor( ( l[ 2 ] + r ) / G ); cz ++ ) {

				const k = cx + ',' + cz;
				( cells.get( k ) || cells.set( k, [] ).get( k ) ).push( i );

			}

		}

		L.lights = src;
		// lightAt( x, y, z, out ): TOWN frame point -> out { r, g, b: what arrives (scene units, linear: the unit the
		// bake's lamp-lit paving is in once multiplied by an albedo / pi), dx, dy, dz: unit vector in the TOWN frame
		// towards where most of it comes from, n: lanterns counted }
		// lightsNear( x, y ): the indices (into L.lights) of the lanterns that may reach a TOWN frame point; lightAt's
		// fifth argument: count only these (whoever knows which of them a wall hides passes the rest)
		L.lightsNear = ( x, y ) => cells.get( Math.floor( x / G ) + ',' + Math.floor( - y / G ) ) || null;
		L.lightAt = ( x, y, z, out = {}, only = null ) => {

			const wx = x, wy = z, wz = - y;
			let r = 0, g = 0, b = 0, dx = 0, dy = 0, dz = 0, n = 0;
			const list = only || cells.get( Math.floor( wx / G ) + ',' + Math.floor( wz / G ) );
			if ( list ) for ( const i of list ) {

				const l = src[ i ];
				const ex = l[ 0 ] - wx, ey = l[ 1 ] - wy, ez = l[ 2 ] - wz;
				const d2 = Math.max( ex * ex + ey * ey + ez * ez, 0.09 ), q2 = d2 / ( l[ 6 ] * l[ 6 ] );
				if ( q2 >= 1 ) continue;
				const w = 1 - q2 * q2, k = w * w / d2;
				const lum = ( 0.2126 * l[ 3 ] + 0.7152 * l[ 4 ] + 0.0722 * l[ 5 ] ) * k / Math.sqrt( d2 );
				r += l[ 3 ] * k; g += l[ 4 ] * k; b += l[ 5 ] * k;
				dx += ex * lum; dy += - ez * lum; dz += ey * lum; // (back to the town frame)
				n ++;

			}

			const len = Math.hypot( dx, dy, dz ) || 1;
			out.r = r; out.g = g; out.b = b; out.dx = dx / len; out.dy = dy / len; out.dz = n ? dz / len : 1; out.n = n;
			return out;

		};
		// the look the bake was lit with (manifest `look`): ambient and moon for whoever shades something of its own
		L.look = bake.look || {};

	}

	// ------------------------------------------------------------------ weather: one state, eased
	const W = L.weather = {
		kind: 'drizzle', // the weather it is settling at (a key of WEATHERS)
		rain: 0, wind: 0, mist: 0, storm: 0, // eased 0..1
		wet: 1, // 0..1 how wet the ground is: rises with rain in a minute, dries over five (the bake's paving is wet at 1)
		flash: 0, // 0..1 lightning in the sky right now (decays in under a second); 0 always with reduced motion
		windDir: [ 0.8, 0.6 ], // unit vector (town x, y) the wind blows towards; it wanders slowly
		gust: 0, // 0..1 the wind right now over its mean (slow noise)
		hold: null, // a weather held by the visitor, or null: it changes by itself
		next: 0, // seconds until it changes by itself
		set( kind, hold = true ) {

			if ( ! WEATHERS[ kind ] ) return;
			W.kind = kind; W.hold = hold ? kind : null; W.next = WEATHERS[ kind ].stay * ( 0.7 + 0.6 * Math.random() );
			L.emit( 'weather', kind );

		},
	};
	let round = 0, strike = 8 + Math.random() * 10;
	{

		const held = Q.get( 'weather' ) || ( settings.weather !== 'auto' ? settings.weather : null );
		if ( held && WEATHERS[ held ] ) W.set( held ); else W.set( ROUND[ 0 ], false );
		const t = WEATHERS[ W.kind ];
		W.rain = t.rain; W.wind = t.wind; W.mist = t.mist; W.storm = t.storm; // (the page opens in its weather, it does not fade in)

	}

	const stepWeather = ( dt, t ) => {

		if ( ! W.hold && ( W.next -= dt ) <= 0 ) { round = ( round + 1 ) % ROUND.length; W.set( ROUND[ round ], false ); }
		const T = WEATHERS[ W.kind ], k = 1 - Math.exp( - dt * 3 / EASE );
		for ( const c of [ 'rain', 'wind', 'mist', 'storm' ] ) W[ c ] += ( T[ c ] - W[ c ] ) * k;
		W.wet = Math.min( 1, Math.max( 0.35, W.wet + dt * ( W.rain > 0.05 ? W.rain / 40 : - 1 / 300 ) ) );
		const a = 0.64 + 0.5 * Math.sin( t * 0.011 ) + 0.2 * Math.sin( t * 0.037 + 1 );
		W.windDir[ 0 ] = Math.cos( a ); W.windDir[ 1 ] = Math.sin( a );
		W.gust = Math.max( 0, 0.5 + 0.35 * Math.sin( t * 0.31 ) + 0.25 * Math.sin( t * 0.83 + 2 ) + 0.15 * Math.sin( t * 2.1 ) ) * W.wind;
		// lightning: a strike is light now and thunder after its distance (the sound part plays it on 'thunder')
		W.flash = Math.max( 0, W.flash - dt * 2.2 );
		if ( W.storm > 0.5 && ( strike -= dt ) <= 0 ) {

			strike = 9 + Math.random() * 22;
			const dist = 300 + Math.random() * 2200, az = Math.random() * Math.PI * 2; // metres away, from where
			if ( ! L.reduceMotion ) W.flash = 1;
			L.emit( 'lightning', { dist, az } );
			setTimeout( () => L.emit( 'thunder', { dist, az } ), dist / 343 * 1000 );

		}

	};

	// ------------------------------------------------------------------ the town clock: the tower strikes
	// The evening does not pass in a baked town (the light is the bake's), but its clock does: the tower bell strikes
	// the quarters of a short hour, so there is a far sound that places the centre wherever one stands.
	let bell = 40, quarter = 0;
	const stepClock = ( dt ) => {

		if ( ( bell -= dt ) > 0 ) return;
		bell = 150; quarter = ( quarter + 1 ) % 4;
		const tw = city.spots.tower && city.spots.tower[ 0 ];
		L.emit( 'bell', { pos: tw ? [ tw.pos[ 0 ], tw.pos[ 1 ], ( tw.height || 30 ) * 0.8 ] : [ 0, 0, 25 ], strokes: quarter === 0 ? 4 : quarter } );

	};

	// ------------------------------------------------------------------ the controls: weather, sound, people
	{

		const ui = document.getElementById( 'ui' );
		if ( ui && ! capture ) {

			const sel = document.createElement( 'select' );
			sel.id = 'weather'; sel.title = 'weather: it changes by itself, or hold one';
			for ( const [ v, n ] of [ [ 'auto', 'Weather: changing' ], [ 'clear', 'Clear' ], [ 'mist', 'Mist' ], [ 'drizzle', 'Drizzle' ], [ 'rain', 'Rain' ], [ 'storm', 'Storm' ] ] ) sel.add( new Option( n, v ) );
			sel.value = W.hold || 'auto';
			sel.onchange = () => { settings.weather = sel.value; save(); if ( sel.value === 'auto' ) { W.hold = null; W.next = 20; } else W.set( sel.value ); sel.blur(); };
			const snd = document.createElement( 'button' );
			snd.id = 'sound'; snd.title = 'sound (key M): rain, footsteps, the tower bell, the fountain - headphones are best';
			const label = () => { snd.textContent = settings.sound ? 'Sound: on' : 'Sound: off'; };
			label();
			L.setSound = ( on ) => { settings.sound = on; save(); label(); L.emit( 'sound', on ); };
			snd.onclick = () => { L.setSound( ! settings.sound ); snd.blur(); };
			const ppl = document.createElement( 'button' );
			ppl.id = 'people'; ppl.title = 'the townsfolk';
			const pl = () => { ppl.textContent = settings.people ? 'People: on' : 'People: off'; };
			pl();
			ppl.onclick = () => { settings.people = ! settings.people; save(); pl(); L.emit( 'people', settings.people ); ppl.blur(); };
			ui.prepend( sel, snd, ppl );
			addEventListener( 'keydown', ( e ) => { if ( e.code === 'KeyM' && ! e.repeat && ! e.ctrlKey && ! e.metaKey && ! e.altKey ) L.setSound( ! settings.sound ); } );

		} else L.setSound = ( on ) => { settings.sound = on; L.emit( 'sound', on ); };

	}

	// ------------------------------------------------------------------ the parts
	const want = ask && ask !== '1' ? ask.split( ',' ) : PARTS;
	const live = [];
	for ( const name of PARTS ) {

		if ( ! want.includes( name ) ) continue;
		try {

			const mod = await import( `./life_${name}.js` );
			const part = await mod.init( L );
			if ( part ) { L.parts[ name ] = part; live.push( part ); }

		} catch ( e ) {

			L.warnings.push( `${name}: ${e && e.message || e}` );
			console.warn( 'life: part left out -', name, e );

		}

	}

	let px = NaN, py = NaN;
	// once a frame, before the town is drawn. P: where the view is { x, y, z, yaw, eye } (town frame)
	L.update = ( dt, t, P, body = null ) => {

		L.time = t;
		L.body = body; // the page's own walker object when on foot (people in the way move it with nav.move), else null
		if ( P ) {

			const pl = L.player;
			const v = isFinite( px ) && dt > 0 ? Math.hypot( P.x - px, P.y - py ) / dt : 0;
			pl.speed += ( Math.min( v, 8 ) - pl.speed ) * Math.min( 1, dt * 10 );
			px = P.x; py = P.y;
			pl.x = P.x; pl.y = P.y; pl.z = P.z; pl.yaw = P.yaw; pl.eye = P.eye ?? 1.65;

		}

		stepWeather( dt, t );
		stepClock( dt );
		for ( const part of live ) try { part.update( dt, t ); } catch ( e ) {

			live.splice( live.indexOf( part ), 1 );
			L.warnings.push( String( e && e.message || e ) );
			console.warn( 'life: part stopped', e );
			break;

		}

	};

	return L;

}
