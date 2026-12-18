// The movie uses every other 50 Hz sample. The comparisons use the entire log.
import tracks from './rollouts.json';

export const flights = tracks.map((track, i) => {
  const distances = track.map(([x, y, z]) => 100 * Math.hypot(x, y, z - 5));
  const closest = Math.min(...distances);
  const end = distances[distances.length - 1];
  const step = distances.indexOf(closest);
  const path = track.map(([x, y]) => [300 + x * 218, 186 - y * 218].join(',')).join(' ');
  return { name: '0' + (i + 1), closest, step, end, path, start: track[0] };
});
