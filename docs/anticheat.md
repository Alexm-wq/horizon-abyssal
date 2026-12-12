# The dedicated server's anticheat

Horizon's dedicated server checks what players send beyond what vanilla checks. It is **on** by default,
every check with it, but only the checks a vanilla client can't trip act on their own: `combat` drops the
attacks of a kill aura, kicks it, and bans it when it comes back and does it again; `ground` drops the
false ground claims of a no-fall or a walk on water (never sending the player back), kicks one that keeps at
it and bans it the second time. `timer` kicks a sped-up game, and `movement` a client that ignores pushes,
steps higher than vanilla or holds its moves back. `prediction` only writes `logs/anticheat.log` (its
`setback`, `alert` and `kick` are 0), and so does `movement`'s speed rule (`speed_acts = false`), until they
have shown no false positive with real players; then they act by default too. An owner changes it in `server.toml`:

```toml
[anticheat]
enabled = true             # false: vanilla's checks only ("moved too quickly", "moved wrongly"...)
alerts = true              # tell online operators (alert_level, default 2) in their chat
alert_level = 2
log = "logs/anticheat.log" # every flag, one line each; "" writes none
strikes = "anticheat-strikes.json" # each player's kicks by check, kept across restarts
lenient_floating = false   # true: no floating kick on a happy ghast, shulker, boat or raft (below)

[anticheat.prediction]     # each check has a table like this one; every key is optional
enabled = true             # false turns this check off
setback = 5                # the thresholds once trusted (0, log only, by default)
alert = 15
kick = 60
decay = 2
ban_after = 0              # the kick (counting this check's earlier ones) that bans instead; 0: never
```

| Check | Acts by default | Thresholds once trusted (`setback`, `alert`, `kick`) |
|---|---|---|
| `combat` | yes: 2, 5, 20 (it kicks; it bans only with a `ban_after` set) | |
| `timer` | yes: 0, 10, 20 (it kicks: 1.1 times as fast in about 20 s, 1.03 times in about 1.5 minutes) | |
| `ground` | yes: 10, 15, 30 (it kicks; it bans only with a `ban_after` set). On the official server's first two hours (67 players, log only), every player not flying or walking on water peaked at level 7; those who were, at 113 to 3749 | |
| `prediction` | no, logs only | 5, 15, 60 |
| `movement` | yes: 0, 4, 8 (it kicks); its speed rule and partial pushes log only (`speed_acts = true` makes the speed rule act) | |
| `dig` | yes: 1, 3, 10 (the action is dropped from `setback` on; it kicks; it bans only with a `ban_after` set) | |
| `place` | yes: 1, 3, 10, as `dig` | |
| `fast_use` | no, logs only | |
| `inventory` | no, logs only | |

It lives in the server for now, in its own crate (`horizon-anticheat`) plus one file of the hub
(`lan/anticheat.rs`), because the native mod API ([modding/src/how-to/native-mods.md](modding/src/how-to/native-mods.md)) has no hooks yet for a
player's moves (the position, the on-ground claim, cancelling a move) or for packet timing. It moves into a
native mod once those hooks exist.

horizon-server checks the section before every start: with a wrong one, `horizon-server start` and `run` don't
start and print the error, which names the key. The game reads it from `server.toml` when it starts
(`horizon-client --dedicated` run by hand reads the same file from its folder, if there is one); a wrong section
there turns the anticheat off, with an error in the log.

`lenient_floating = true` spares more players vanilla's floating kick ("Flying is not enabled on this
server"), as the Season 3 server did: a player whose feet are within reach of the top of a happy ghast, a
shulker, a boat or a raft, a rider whose mount flies or levitates, and a rider whose vehicle rests on a
happy ghast or a shulker. Its reach is wider than vanilla's collision with those entities, so it is off by
default, and the floating kick is then vanilla's. It needs the anticheat on.

## How a check acts

A check that fails **flags** the player: the check's violation level (VL) rises (by 1 for most flags) and
falls back by `decay` every second. From `setback` on, the move or action is cancelled and the player is
put back where the server last had them (`combat` drops the attacks instead, and `ground` only drops the
claim: `setback = 0` makes it log only); from `alert` on, the console, the log and the online operators
are told (at most once a second per player and check); from `kick` on, the player is disconnected with
"Kicked by the server's anticheat". A threshold at 0 turns that action off.

A check's kicks are counted for each player, across sessions and restarts (`strikes`,
`anticheat-strikes.json`). The kick that reaches the check's `ban_after` bans instead: the player goes
into `banned-players.json` as `/ban` puts them, with "Horizon anticheat" as the source and "Horizon
anticheat: <check>" as the reason, and is sent away with vanilla's ban message. A ban starts the count
again, so a player an operator pardons (`/pardon`) is kicked once more before another ban. By default no
check bans (`ban_after = 0`); `ban_after = 2` on a check bans at its second kick.

The server replaces the strikes file only after writing and flushing a complete new copy in the
same directory, preserving symlink targets and file permissions. A missing file starts an empty
history; an unreadable or invalid file writes a warning to the server log and keeps counts in
memory without overwriting the file on disk. A failed save writes a warning and leaves the last
complete file in place. Set `strikes = ""` to keep counts only until the server stops.

A kick or a ban is always told, even below `alert`: a warning in the console, the log line (with what the check
saw) unless `log = ""`, and a line in the chat of the online operators (`alert_level`) unless `alerts = false`, so
an operator can pardon a ban that was wrong.

Every flag goes to `log`, with the time, the player, the check, its level, what it saw and what was done:

```
[2026-10-30 17:29:55] Steve failed timer (VL 11.2): ticks ran 240 ms ahead of the clock
[2026-10-31 18:02:11] Alex failed combat (VL 20.0): attacked without swinging (1 more attacks than swings in a tick), kicked (1 of 2 before a ban)
[2026-10-31 18:09:40] Alex failed combat (VL 20.0): attacked entities 41 and 57 in one tick, banned
[2026-11-01 03:14:02] Steve failed prediction (VL 12.4): moved up to 0.173 blocks off what its keys allow (1 tick; off +0.000 +0.173 +0.000, moved 0.281, air sprinting, keys forward jump sprint, at 12.30 64.00 -5.50, velocity +0.000 +0.248 +0.000)
```

A `prediction` line ends with its worst tick as the replay played it: where the client said it went less
where the replay ended (x, y, z), how far the client said it moved, and what the replayed body was doing
(`ground` or `air`, then `water`, `gliding`, `sprinting`, `sneaking`, `swimming`, `flying`, `riding`), so a
lag, a glide or a ladder can be told from a cheat before the check acts. Then the tick's keys, where the
client said it ended (x, y, z) and the replay's velocity: enough to find the place again and play the tick
there. Last come the dimension and the item in use: `using none`, or the item and the server's ticks of its
use, or a Riptide trident the client raised that the server's copy didn't (`the client's, riptide <level>`),
which slows the replay as any item in use.

## Checks

| Check | Catches | How |
|---|---|---|
| `timer` | a sped-up game (more ticks a second than the server's clock) | vanilla's client ends each tick with ServerboundClientTickEndPacket, at the server's tick rate, and answers the ping that ends each server tick before it runs the ticks its frame owes. Each tick end adds a tick to the time the client's ticks have spent; that time is never taken as more than 250 ms behind the send time of the first ping the client answered since its last tick end (it had got that far), and what it spends beyond the server's clock when the tick end is heard is counted, once, 1 on the level for each 80 ms (at most 3 a second, the rest kept for the seconds after, `decay` 0.15). A client's ticks never come before its clock lets them, and reach the server after they were sent, so whatever its connection does (latency that rises or clears slowly, stalls in either direction and their backlog, a frozen frame that catches up, a server tick that stalls) an honest client is never counted; a client that slows down to save up for a burst saves 250 ms at most. The server matches answers to pings up to 30 s old (the keep-alive timeout), so a backed-up upload's late answers still count; answers to pings no newer than one already taken are ignored (vanilla answers pings in order). A client that has answered no ping for 10 s is held to 10 s behind the server's clock, plus its latest silence (no tick end heard for a second or more, at most 30 s, running down as time goes by), so a stall's backlog still counts nothing; one silence's credit isn't added to the next. 200 tick ends (10 s) heard with no ping answered in time write a log line, and again every minute it goes on, with no level. The time starts 10 s behind at the first tick end, and starts again for 40 ticks after a tick-rate change. A balance that wall-clock time fills also logs a client more than `tolerance_ms` (300) ahead, with no level, once in 10 s: a quiet connection banks at most `max_lag_ms` (1000), and none is logged in a server tick over 250 ms or in the 40 ticks after one. |
| `ground` | no-fall (claiming the ground to skip fall damage) and walking on water | a move that says it ends on the ground is judged only when every block around the feet (0.6 below them, 1/16 wider than the body) is air or a fluid (a block beside the body with another on it doesn't count: a wall has nothing on it to stand on), nothing collides a tenth of a block down, and no boat, minecart, shulker or happy ghast is near. Anything else (powder snow, scaffolding, a waterlogged slab...) isn't judged. A false claim is dropped, so vanilla's fall damage follows (not while the check only logs); the player is never sent back, and a move whose claim was dropped never counts toward vanilla's floating kick (sent back into the air it claimed to stand in, an honest player on a block the server doesn't have claimed it again until that kick: only the anticheat's own kick, logged and told to the operators, ends a false claim); creative, spectators and gliders are skipped (no fall damage to dodge), and so is a claim standing still where the server has the player at rest, on the ground or not falling (no fall to skip; hovering is vanilla's floating kick); one without a new position while the server has the player falling is judged, and the same claim again at the spot where one was dropped is dropped without another flag. |
| `prediction` | speed, step, fly, jesus: any move vanilla's movement can't make from the player's own keys | each client tick (the packets between two ServerboundClientTickEndPackets: keys, sprinting, rotation, the move) is recorded, and every server tick ends with a ping so the server knows from which client tick on what it changed (a push, a teleport, an effect) was in effect. A client whose answers are more than 100 pings (5 seconds) behind is taken to have handled all but the last 100, and flagged once a second while they are, weighing a tick as far off as one can. Each tick is then played again with the client's own movement code, from where the last one ended (it starts at a teleport the client accepted), and compared with where the client said it went; the replay then goes on from the client's position. What the server sent the player that changes its movement (a velocity, an explosion's knockback, attributes, effects, the sprinting flag) is applied on the first client tick that had seen it, so a client that ignores a push (anti-knockback) is off too; attributes and effects are kept as each packet left them, since the server's own may have changed again before the client handles the first change. The keys and sprinting are the client's own (its sprint commands, not the server's player, whose sprint a hit stops), so they are never guessed; a sprint the server stopped that the client says goes on is played only if vanilla's client starts it again (the sprint key held, or forward pressed again); what the server can't know is tried (the ground on the first tick after a teleport, the item use on the tick the server's changed; the client's use and release packets mark the client tick they came in, so a use heard in a burst slows only its own ticks, up to its release, and as its own item does: what the server made of each use when it heard it), and of two guesses that land the same, the one with the ground the replay stood on up to the teleport is kept. Not played: riding, sleeping, dead, spectators. A move that lands farther than `tolerance` (0.03 blocks) from the replay flags, weighing its offset in tolerances (at most 5 a tick); the setback puts the player back where its moves last agreed. What the replay can't play yet excuses the tick, and the ticks after it until the moves agree again (2 seconds at most): another entity or player within 3 blocks (a push, a boat or shulker to stand on, a firework to fly with; not an item, an experience orb, a painting, an item frame, a marker, a display, an interaction or a leash knot, which move no one), an entity within 4 blocks that the server removed and the client hadn't heard of yet, a block change within 4 blocks the client hadn't seen or the server hasn't sent yet, abilities (a game mode, flight, a glider put on) the client hadn't seen, a moving piston, a chunk around the player the client doesn't have, a teleport that keeps the player's motion (an End gateway's). A Riptide launch is told from the client's packets, not from the server's copy of the player (which refuses launches a client makes in good faith): a use and a release of a Riptide trident at least 9 client ticks apart, raised wet and not one use from breaking, still in that hand when let go at a position wet by the server's blocks or rain (another slot, the hands swapped, the trident taken, a respawn or a level change ends the charge, and the slowing with it). The replay gives its body the trident's push along the look (1.5 blocks a tick, 0.75 more a level above I) and the lift from the ground, then plays the spin with the same movement code; each of its 20 ticks is judged alone, and the push's tick may be off only by a lift a ceiling cut short; a tick off by a change near it the client hadn't seen is excused, as any other, with the prediction check off too. A push stronger than the level's, in another direction, a second one or one after the spin flags `blatant`. The hub's own "moved too quickly" limit still sends a launch heard in a burst back, and flags it `blatant` unless it went the launch's way from where the release found the player: along the look as far as the level reaches on the ticks heard, the lift above, the fall below, and only within the spin's 20 ticks. A teleport ends that way. Around a fast player (an elytra) these distances grow by two ticks of its speed, as what the server has around it is a tick or so behind. Under an excuse the replay takes the client's velocity, so it agrees again within a few ticks (not where a block holds the player, a cobweb or powder snow: neither has a velocity there). When the server can no longer replay the ticks or changes it kept (it stalled for seconds), the replay starts again from the server's own position for the player and is excused until its moves agree with the client's again (40 ticks at most), so the check goes on without waiting for a teleport. A client tick heard 20 or more pings behind (a lag spike's backlog, played at once) is excused, and so are the ticks after it until the moves agree, while the player's credit lasts: 200 such ticks, each costing 68, earned back at 1 for each tick that agrees exactly and isn't itself behind, so a client that lags on purpose earns one excused tick per 68 that agree. The credit goes on through riding and sleeping as it is; a respawn, a level change and a reconnect within 10 minutes keep it too, topped up to 140 ticks at most once in 10 minutes (one honest lag burst where clients lag most), and a second login goes on with the lower of the two connections' credits. While the credit lasts, the hub's own "moved too quickly" limit still sends such a client back but doesn't flag `blatant`. It costs one ping and one replayed tick a tick per player. |
| `blatant` | gross speed and flight far beyond the replay | logs only by default. Beside its level it keeps a *shadow score* that only logs: each gross tick weighs how many times its limit it went over by (1 to 5; a refused move 5) against `shadow_kick` (28) with `shadow_decay` (0.3) a second, and `shadow_ticks` (40) gross ticks within `shadow_window_s` (600) seconds count too; either writes a "would be kicked" line and nothing else. `shadow_kick = 0` or `shadow_ticks = 0` turns that part off. |
| `movement` | anti-knockback, step, blink, omni-sprint, and speed below `blatant`'s line | the ticks `prediction` plays again, with none excused by the replay or in the drift after an excuse, none in water, gliding, swimming, flying or riding, none in the first 40 ticks after the replay starts again from lost history, and none in or 20 ticks after a burst heard with an item in use. Each weighs 2: a push the server sent (a velocity, an explosion's knockback, at least 0.1 blocks a tick across or up) that the client's next tick took less than 0.6 of along it (a tick with no position is one the client stood still in), but only up on a tick the client attacked or the one after (a sprinting hit, or one with a Knockback or `attack_knockback` weapon, on another player in the same level within 7 blocks, or a spear's stab, slows the attacker across, `Player.causeExtraKnockback`), and not while it loads a level, nor one the client's tick before went along by 0.6 of, across and up (a mob's knockback goes out as it happens, ahead of the tick's ping, so the client may take it a tick before the replay does); a tick on the ground with no push that climbed more than 0.65 blocks and ended 0.4 above the replay; a sprint said on 3 ticks in a row with the backward key held and not the forward one, out of water (`LocalPlayer.aiStep` stops a sprint with no forward impulse before the tick moves, and the client says so with that tick's keys; the replay plays such ticks walking), and again every 10 ticks it goes on; 25 client ticks in a row without a position (vanilla's client sends one at least every 20 ticks, however still it stands; not while the player watches through another entity or loads a level, when it sends none, for at most 30 s of loading, and for 2 seconds after). A turn the game excuses (the surroundings below) still counts its unsent positions and backward sprints; when only entities and players near it excused it, none of them solid (a boat, a raft, a shulker, a happy ghast), also its steps (`Entity.push` lifts no one) and its pushes that fell short across by more than 0.075 blocks for each of them (`Entity.push` moves a player 0.05 a tick on each axis): a melee hit always has its attacker near. Log only: a push taken less than 0.9 of and short by 0.03 blocks or more, and the speed rule, which adds up how much farther across than the replay each tick with a direction key held went (at least 0.005 blocks a tick): a few percent of speed, no slowdown while using an item or in cobwebs, soul sand or honey, faster hops and strafes. These keep a shadow score with the same `kick` and `decay` and write a "would be kicked" line, at most once a minute; `speed_acts = true` puts the speed rule on the level. Weights under 0.5 add up, losing `decay` a second, and are flagged together once they reach it. Counts alone never excuse the replay. |
| `combat` | a kill aura: attacks a vanilla client can't send | vanilla's client attacks from one place only (`Minecraft.startAttack`, once a client tick, with no screen open): the entity under the crosshair, picked once a tick with the look the tick then reports (`LocalPlayer.sendPosition`), then it swings (ServerboundPunchPacket) at once. An attack with no swing before the next attack or the tick's end (a kill aura hiding its swing), or a second entity attacked in the same client tick (a multi-target aura), flags once, weighing 1; two entities of one tick more than 90 degrees apart around the player's eyes weigh 5 (the angle left after each target may have moved its speed over the client's ping and two ticks more). A tick's target more than 90 degrees around from the last tick's that the yaw the tick reported doesn't face (seen from above, the look's line misses it by more than its slack, its speed over three ticks more as the client draws others behind, a mob's box a block more, a big one's three, and the eyes' own movement) weighs 2: an aura that ends a tick between its targets without turning. From `setback` (2) on the player's attacks are dropped until the level decays below it (`decay` 0.5 a second); `kick` is 20. What only a client in a corner case could do logs only, a line a kind each five seconds ("would fail combat ...; log only"): 25 attacks a second held for six seconds with no pause of four ticks, by both the client's ticks and the server's (a drag clicker's strokes reach 45 a second but last a few seconds, and the finger lifts between them); click bursts adding up (each run between pauses adds its attacks past 5 and 20 a second, the sum drains 2 a second and logs from 60: bursts of 30 a second two seconds on and one off log within about 20 seconds, and so do a drag clicker's strokes); either counts at most 3 attacks of one client tick heard on one server tick (a client that froze sends the freeze's clicks in its next tick); 40 intervals in a row to the exact client tick; three swaps within two seconds to a target more than 90 degrees around from the one of the tick before; an attack with a shield, bow, crossbow, trident or spyglass the client said it raised two ticks before and hasn't let go of or dropped, while the server has it in use (`handleKeybinds` skips the attack key then); an attack with a container open or in bed once the client answered a ping sent after it opened, two of its ticks before, and the state outlasted the attack into the server's next tick (`Minecraft.tick` skips the keys while a screen is open); an attack the server takes as falling whose hop took off where the replay of the client's own moves stayed on the ground, unless the replay was excused over it (a critical hit's fall the client's moves didn't make). Fast clicking only logs: the server already scales each blow by its own attack strength (`Player.attack`) and drops an attack under `cannotAttackWithItem`, so attack speed itself isn't judged; a dead player's attacks are dropped before the check (`hasClientLoaded`). It costs nothing until a player attacks. |

| `dig` | a nuker, fast break, digging through walls or out of reach | vanilla's client acts on blocks once a client tick, on the block its tick picked (`Minecraft.tick` picks once, from the eyes at the position it last sent, along the look it sends at the end of the same tick). Each of these flags 1 and, from `setback` on, the action is dropped (the block goes back to the client): a second block dug in one client tick (an ABORT names the dig it ends and isn't counted); a STOP with less than `fast_break` (0.5) of the block dug by the client ticks since its START at the best speed the player could have had (on the ground, out of water, without mining fatigue, with the highest Efficiency, break speed and haste it had since its client last answered the per-tick ping sent after a change (at most 10 seconds; without the prediction's pings, over its ping and 6 more client ticks, at most 2 seconds): the server changes those at once on a tool switch or an effect's end, and the client mines at the old ones until it hears; 26.3's server breaks such a block anyway with its delayed destroy), and each STOP from the `fast_break_streak`th (4) in a row with less than `fast_break_log` (0.9) dug; a block more than a block past the player's block interaction range from the nearest eye its poses may have (in water or under a low ceiling, the swimming and crawling eyes too, as the client takes those poses a tick or more before the server); a START that no eye can see past two solid blocks, judged as the game takes the START, with the actions before it applied (blocks the server changed in the last 5 seconds, the player's own accepted digs among them, and changes of the same server tick not sent yet don't count; a block is judged once a client tick); a block the tick's look misses by more than 0.75 blocks. Near misses (`fast_break_log`, 0.9; half a block past reach; one block in the way; 0.2 off the look) only log, at most once a second. Everything is counted in client ticks, so latency and bursts change nothing; a client from before 1.21.2 (`accept_older_clients`), which sends no tick ends, isn't judged by the second-block and fast-break rules. Creative players, spectators, riders and players a teleport waits for are not judged. |
| `place` | a scaffold, fast place, air place, placing through walls or out of reach | the same for uses on blocks (ServerboundUseItemOnPacket, whose hit point is the client's own): a second block in one client tick, out of reach, a hit point behind two solid blocks, a face the eyes are more than a quarter block behind, or a hit point more than 0.75 blocks off the tick's look. A use on a block the server has as air (vanilla's pick hits only blocks with an outline) only logs, as a ghost block the client still has is one too; blocks the player used or placed against lately and blocks the server changed in the last 5 seconds don't count. |
| `fast_use` | an item used every client tick | an item used in each of `streak` (60) client ticks in a row: vanilla's held use waits 4 ticks between uses, and clicks leave gaps. Eating, drinking and drawing a bow are timed by the server's own ticks, as vanilla's are. It only logs. |
| `inventory` | inventory moves, chest stealers and auto-totems | vanilla's client clicks slots only from a screen, and opening one lets go of every key: a click or a window close with movement keys still held by the client's input two client ticks after a click made with them held flags (a screen the server opens can take a click a frame before the tick that lets go of the keys); so does a tick with more than `burst` (100: shift + double-click sends one click per matching slot in one frame) clicks, and a click that puts a totem of undying in the offhand within `totem_ticks` (4) client ticks of one being used up (a player first opens the inventory and finds the totem, and the count includes the ticks the use took to reach the client). It only logs. |

More checks (aim, anti-xray) come in their own pull requests; this table lists the ones in this
version.

## Flag windows

`prediction` logs only because real players trip it where the fuzz can't (a riptide at a water's
surface, play 200,000 blocks out, an elytra landing, a flying machine): the fuzz's honest player moves
with the same code the replay plays. The recorder keeps such moments so later builds can be played
against them. It is off by default:

```toml
[anticheat.recorder]
enabled = false
dir = "anticheat-windows"   # relative to the server's folder
before_seconds = 30         # kept before a flag
after_seconds = 10          # recorded after it; a flag in an open window extends it...
max_seconds = 120           # ...to at most this long
sample_rate = 0.01          # share of player-minutes of clean play written too
min_free_gb = 5             # no window written with less disk free
max_mb_per_day = 500        # nor once the day's windows reach this
retention_days = 14         # older windows are deleted
```

While it runs, each player's last turns of the replay are kept in memory (at most 8 MB a player, places and flags
included; the flags at most 1 MB of it, and any over that are counted as "flags not kept"), with a
keyframe every 5 seconds. Any flag of any check (logged only or not, a setback, a kick), and a random
`sample_rate` of clean player-minutes, writes a **window** (`<time>-<player>-<trigger>-<tick>.acw`, gzip):
the replay's state at a keyframe, then each server tick's turn as the replay took it in (the client's
ticks and pongs, what the server sent that changes its movement, what the replay read of the server's
copy of the player, what it made of the ticks), what the excuse rules read (entities, players, pistons and
unsent blocks near, loaded chunks, riptide, glide, fireworks), the flags with their levels, and the blocks
around the way the replay's body took and where its collisions looked, as they were at the start, by name, with each later change in its place (bulk edits and
a transaction's writes included; a chunk loaded or replaced whole after the path reached it marks its
blocks incomplete). It holds the
player's name and UUID, no address and no chat. The files are written by a thread of their own; when it
is behind, a window is dropped and counted; errors are logged once and never touch the game. Windows
due together are made one a server tick, over all levels; a window open when its player changes level
is made in the level it was recorded in. A stop makes the windows open in every level and takes at most
2 seconds, in all, to hear the levels' last blocks, make them and for the thread to write them; those it can't are counted. A window
never replaces a file: one of the same name is written as `<name>-1.acw` (a file system without
hard links writes none, and says so once). Free space that can't be read
counts as too little, and partial files a stopped write left are deleted with the old windows, hourly.

Play them through the current build: per window, the turns flagged live and the turns flagged now,
and apart from them the flag events the windows hold, by check (those aren't played again). The run
fails when no window was read, one was refused, or one plays differently now;
`ANTICHEAT_WINDOWS_STRICT=0` only reports them, to compare a build that changed the replay.

```sh
ANTICHEAT_WINDOWS=/path/to/anticheat-windows cargo test -p horizon-client-lib --no-default-features --lib \
  lan::prediction::tests::windows -- --nocapture
```

The game's excuse rules run again on what each window read around the player every turn (entities,
players, moving pistons and unsent block changes a few blocks farther than the rules look, the chunks
the client has, riptide, glide, fireworks, the loading screen), so a change to them shows on real play;
`ANTICHEAT_WINDOWS_VERDICT=recorded` takes the verdict they gave live instead. A turn whose lists were
cut (more near the player than a window keeps) keeps the verdict given live.
`ANTICHEAT_WINDOWS_CLEAN=name,name` (`*`: everyone) fails the run when a window of those players flags
now; `ANTICHEAT_WINDOWS_LIES=1` also tells lies on each window's ticks (speed, rise, boost, fly, a lighter
fall) and says how many the replay catches. A build reads only its own window format.

## Writing a check

- The rules are in `crates/horizon-anticheat` (no game state: unit-test them there); the hub runs them
  where it handles the packet (`crates/horizon-client/src/lan/`) and calls `Hub::flag`, which carries out
  setback, alert and kick (`lan/anticheat.rs`).
- A check is one entry in the `checks!` table of `horizon-anticheat/src/lib.rs`: its name in
  `server.toml`, its default thresholds and its own settings.
- Predict what vanilla allows (effects, ice, elytra, riptide, vehicles, knockback, levitation, slime,
  bubble columns, latency). A false positive is worse than a missed cheat: when unsure, don't flag.
- A clean player must cost nothing: no work per tick unless the check needs it, and none at all while the
  anticheat is off (`Hub::anticheat` is `None`).
- A new check that a vanilla client could trip ships logging only (thresholds at 0), until real players
  have shown it no false positive.
- Original code only (CONTRIBUTING.md): written from vanilla 26.3 and public descriptions of what cheats
  do. Never read, copy or paraphrase another anticheat's source (Grim, NoCheatPlus, Vulcan, Matrix,
  Spartan, Paper's anti-xray...), its decompiled jars or docs quoting its code.
- Test it both ways in `tools/anticheat_e2e.py`: a horizon-bots cheat is caught, legit bots are never
  flagged, and nothing happens with the anticheat off.

```sh
cargo build --profile fast -p horizon-game --bin horizon-client
cargo build --profile fast -p horizon-bots
python3 tools/anticheat_e2e.py --bin-dir target/fast
python3 tools/server_bench.py --servers horizon --bots 60 --behaviour walk --anticheat   # its cost
python3 tools/server_bench.py --servers horizon --bots 60 --behaviour walk --ground --anticheat   # survival, on the ground
```
