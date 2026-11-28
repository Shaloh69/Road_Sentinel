import { Router, Request, Response } from "express";
import { query } from "../config/database";
import { activeSignMode, isSignDisabled } from "./sign-mode";
import { vehiclesSql } from "../database/vehicles";

const router = Router();

// GET /api/public/status — road-status summary for the community "live status"
// page AND the per-approach state each physical sign follows.
//
// ── PHYSICAL LAYOUT, which drives everything below ────────────────────────
//
// Two cameras face OUTWARD from the blind curve, one on each approach, with an
// LED sign mounted directly beneath each camera. A sign therefore faces the
// traffic its own camera is watching.
//
//        approach A                 approach B
//     [cam A] --> ) ) )  curve  ( ( ( <-- [cam B]
//     [sign A]                          [sign B]
//
// That makes state PER-APPROACH, not global:
//
//   * An incident seen by camera A concerns the driver in front of sign A, so
//     only sign A reacts. Sign B has nothing to warn about and stays SAFE.
//     Lighting both would train drivers to ignore a sign that is often lit for
//     something happening where they cannot see it.
//
//   * A vehicle seen by ONE camera is hidden from the driver on the OTHER
//     side of the curve, so it lights only the OPPOSITE sign: camera A sees a
//     car coming -> sign B shows VEHICLE INCOMING, sign A stays SAFE (and the
//     reverse). Changed 2026-11-03 at the user's request; it used to light
//     BOTH signs, and only when both approaches had a vehicle at once.
//     Vehicles marked "leaving" do not count (see the detection query): a car
//     driving away past camera A has already come through the curve.
//
// `state` remains the overall figure for the public web page; `signs` carries
// the per-approach state the bridges follow.

const VEHICLE_ALERT_SECS = 8;

// How long an incident keeps driving the physical signs and this page.
//
// WHY THIS EXISTS: the incident query used to filter on `status = 'active'`
// with no time bound at all, so ANY unresolved incident pinned the state to
// "incident" indefinitely. A speeding record from 2026-08-20 was still putting
// both roadside signs into flashing STOP two weeks later, with zero cameras
// online. For a safety sign that is worse than showing nothing: a warning that
// is always on is one drivers learn to ignore.
//
// Five minutes is long enough for an incident to be seen and acted on, short
// enough that a forgotten row cannot hold the sign hostage. Unresolved older
// incidents still appear in the dashboard and the incidents API — they just
// stop driving the sign.
const INCIDENT_ALERT_SECS = Number(process.env.INCIDENT_ALERT_SECS || 300);

// incidents.incident_type (an ENUM in migrate.ts) -> the wire word the sign
// firmware understands. Anything unmapped falls back to a generic STOP, which
// is the safe direction to fail: an unrecognised incident still warns.
const INCIDENT_SIGN_STATE: Record<string, string> = {
  crash: "crash", // CRASH / AHEAD      red
  stopped_vehicle: "stopped", // STOPPED / VEHICLE  red
  congestion: "congestion", // TRAFFIC / AHEAD    yellow
  speeding: "speeding", // SLOW / DOWN        yellow
  // wrong_way, illegal_parking, other -> "incident" (generic STOP).
  // wrong_way has no dedicated screen: nothing in the pipeline can detect it
  // (detections.direction is never populated), so a screen for it would be
  // unreachable by design rather than merely unused.
};

router.get("/", async (_req: Request, res: Response) => {
  try {
    const [incidentRows, detectionRows, cameraRows, todayRows] =
      await Promise.all([
        // Most recent qualifying incident per approach.
        query<
          {
            camera_id: string;
            incident_type: string;
            severity: string;
            timestamp: string;
          }[]
        >(
          `SELECT i.camera_id, i.incident_type, i.severity, i.timestamp
             FROM incidents i
             JOIN (
               SELECT camera_id, MAX(timestamp) AS mt FROM incidents
                WHERE status = 'active'
                  AND timestamp >= NOW() - INTERVAL ? SECOND
                GROUP BY camera_id
             ) latest
               ON latest.camera_id = i.camera_id AND latest.mt = i.timestamp
            WHERE i.status = 'active'`,
          [INCIDENT_ALERT_SECS],
        ),
        // Grouped by camera so this counts DISTINCT approaches — twenty
        // detections from one camera must not look like two cameras agreeing.
        //
        // Vehicles LEAVING the curve are excluded. The cameras face outward,
        // so one car driving through is seen approaching on one side and
        // leaving on the other seconds later; counting both made a single car
        // look like a two-approach conflict and lit both signs. Only a
        // confirmed "leaving" is dropped: no direction yet (seen in one frame,
        // or crossing sideways) still counts, so an approaching car is never
        // missed for want of tracking.
        //
        // Parked vehicles are excluded too. Rows already flagged stationary
        // are skipped, and so is a vehicle whose stationary marker came AFTER
        // its first sighting (that first frame has no speed yet, so it was
        // posted as moving) — otherwise every parked car lit the sign for
        // VEHICLE_ALERT_SECS each time its track restarted.
        query<{ camera_id: string; last_seen: string }[]>(
          `SELECT camera_id, MAX(timestamp) AS last_seen FROM detections
           WHERE timestamp >= NOW() - INTERVAL ? SECOND
             AND (direction IS NULL OR direction <> 'leaving')
             AND stationary = 0
             AND (vehicle_id IS NULL OR vehicle_id NOT IN (
                   SELECT vehicle_id FROM detections
                    WHERE stationary = 1 AND vehicle_id IS NOT NULL
                      AND timestamp >= NOW() - INTERVAL 10 MINUTE))
           GROUP BY camera_id`,
          [VEHICLE_ALERT_SECS],
        ),
        query<{ id: string; online: number }[]>(
          `SELECT id, (status = 'online') AS online FROM cameras`,
        ),
        query<{ vehicles: number; incidents: number }[]>(
          `SELECT
             (SELECT COUNT(*) FROM ${vehiclesSql("timestamp >= CURDATE()")} v) AS vehicles,
             (SELECT COUNT(*) FROM incidents  WHERE DATE(timestamp) = CURDATE()) AS incidents`,
        ),
      ]);

    const camerasWithVehicles = new Set(detectionRows.map((d) => d.camera_id));

    const incidentByCamera = new Map(incidentRows.map((i) => [i.camera_id, i]));

    // ── Per-approach state ────────────────────────────────────────────────
    const signs: Record<string, Record<string, unknown>> = {};

    for (const cam of cameraRows) {
      const inc = incidentByCamera.get(cam.id);
      let signState = "clear";
      const signDetail: Record<string, unknown> = {};

      // Vehicles coming from the OTHER side of the curve — what this sign's
      // driver cannot see.
      const fromOtherSide = [...camerasWithVehicles].filter(
        (id) => id !== cam.id,
      );

      if (inc) {
        // An incident on THIS approach outranks an oncoming vehicle: it is
        // more specific, and more urgent to the driver in front of it.
        signState = INCIDENT_SIGN_STATE[inc.incident_type] ?? "incident";
        signDetail.incident_type = inc.incident_type;
        signDetail.severity = inc.severity;
      } else if (fromOtherSide.length > 0) {
        signState = "vehicle";
        signDetail.seen_by = fromOtherSide;
      }

      // An admin can blank a sign without stopping its camera. The bridge reads
      // this and clears its panel; state is still computed and reported above so
      // the public page and the dashboard are unaffected — only the LED goes
      // dark. Kept separate from `state` for exactly that reason.
      signs[cam.id] = {
        state: signState,
        detail: signDetail,
        disabled: isSignDisabled(cam.id),
      };
    }

    // ── Overall state, for the public page ────────────────────────────────
    let state: "incident" | "vehicle_incoming" | "clear" = "clear";
    let detail: Record<string, unknown> = {};

    if (incidentRows.length > 0) {
      state = "incident";
      const first = incidentRows[0];

      detail = {
        incident_type: first.incident_type,
        severity: first.severity,
        camera_id: first.camera_id,
      };
    } else if (camerasWithVehicles.size > 0) {
      // Any oncoming vehicle now lights a sign (the opposite one), so the
      // public page reports it whenever a camera sees one.
      state = "vehicle_incoming";
      detail = { seen_by: [...camerasWithVehicles] };
    }

    res.json({
      success: true,
      data: {
        state, // "clear" | "vehicle_incoming" | "incident"
        detail,
        // Per-approach state, keyed by camera id. Each bridge reads its own
        // entry; a bridge with no camera id configured falls back to `state`.
        signs,
        // Transient display-mode override. Null in normal operation.
        //
        // Takes precedence over road state, by request: activating it
        // overwrites whatever the sign is showing. Two things keep that safe
        // rather than merely brief — it self-expires server-side, and the
        // animation is one-shot, so the firmware returns the panel to status
        // duty when the sequence ends. Worth knowing: while it runs, a genuine
        // incident will not be displayed.
        sign_mode: activeSignMode(),
        cameras_online: cameraRows.filter((c) => c.online).length,
        cameras_total: cameraRows.length,
        vehicles_today: todayRows[0]?.vehicles ?? 0,
        incidents_today: todayRows[0]?.incidents ?? 0,
        updated_at: new Date().toISOString(),
      },
    });
  } catch (err) {
    res
      .status(500)
      .json({ success: false, error: "Failed to fetch public status" });
  }
});

export default router;
