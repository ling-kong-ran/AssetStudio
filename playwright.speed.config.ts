import base from "./playwright.config";

// How quickly the app answers (tests/*.speed.ts), apart from `npm test`: those specs only say whether a result is right and
// wait as long as a busy computer needs. `npm run test:speed`, with nothing else running on the computer.
export default { ...base, testMatch: "**/*.speed.ts", use: { ...base.use, trace: "off" as const } };
