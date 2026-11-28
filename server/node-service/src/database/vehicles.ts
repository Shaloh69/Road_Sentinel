// One row per VEHICLE, not per detection row. A passing vehicle is written
// about once a second while in view (plus its first sighting), so COUNT(*)
// over detections counted one car 3-10 times. Rows share the AI tracker's
// vehicle_id; rows without one (written before 2026-11-28) stay one vehicle
// each, as they were counted before. A vehicle with a stationary marker
// (parked: never moved) is not traffic and is left out.
// `where` filters detection rows and may use ? placeholders.
export function vehiclesSql(where: string): string {
  return `(SELECT COALESCE(vehicle_id, CONCAT('row-', id)) AS vkey,
                  MIN(camera_id)    AS camera_id,
                  MIN(timestamp)    AS timestamp,
                  MAX(vehicle_type) AS vehicle_type,
                  AVG(speed)        AS speed,
                  MAX(speed)        AS max_speed,
                  MIN(speed)        AS min_speed
             FROM detections
            WHERE ${where}
            GROUP BY vkey
           HAVING MAX(stationary) = 0)`;
}
