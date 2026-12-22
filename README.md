# AngPaw

Put your pet on a money packet. Every friend who opens it chooses a rescue animal to feed.

**Try it:** https://angpaw.pages.dev, or open the packet from the demo video: https://angpaw.pages.dev/#/p/mochi (it refills itself, so there is always a share left)

![Four money packets with pets on them](docs/cover.png)

AngPaw is an independent prototype and is not run by PetFinder.my. Animals, rescuers and sponsors are fictional. All payments are simulated.

## How the money moves

1. A pet owner puts a photo of their pet on a packet, fills it (for example RM 20) and sends the link to a family chat.
2. Each friend opens one share. It is not cash for them: they are dealt three rescue animals and choose which one their share feeds.
3. The share goes to that animal's checked need. Whatever nobody opens in 48 hours goes to the animals with the greatest need.
4. PetFinder.my receives the optional share the sender adds (15% is suggested, and can be changed or removed).
5. For RM 10 the sender can also print the packet at home: an A4 file with two paper packets, their pet on the front and a code on the back that opens the digital one. Half of that feeds an animal, half goes to PetFinder.my less the bank fee.
6. A brand can fill a "drop" for strangers. It is paid out only for opens that look like a person.
7. A rescuer lists an animal under "For rescuers". It can be dealt only after a volunteer has compared the listing with the clinic bill (in the demo, you play the volunteer).

One payment brings in several givers. That matters where the bank charges a flat fee: a RM 20 packet by card costs RM 1.28 in fees, while five separate RM 4 gifts would cost RM 5.28 (FPX: RM 2.50 against RM 12.50). With DuitNow QR, which charges a percentage, the fee is RM 0.28 either way.

## What the models do

| Job | Method | Where it runs |
|---|---|---|
| Cut the pet out of the photo, find its head, tell cat from dog, refuse photos without a pet | One 2.9 million parameter network, 3 MB, on a 12 KB WebAssembly runtime written for it. Its cat-or-dog read-out was retrained on PetFinder.my listing photos | Visitor's device |
| Estimate how long a new listing is likely to wait, and say what moves the estimate | 120 small trees trained on 14,993 PetFinder.my listings, 32 KB of JSON written by the notebook | Visitor's device, and again on the server |
| Decide what to suggest: amounts and the PetFinder.my share | Response model fitted on a randomized experiment with 684,048 donation-page visits | Fixed settings |
| Decide which three animals to deal | The waiting estimate with listing quality evened out, and how empty the goal is, with 20% pure chance | Server, microseconds |
| Protect sponsor money | Open checks, random deals, and a steering test that uses family packets as the control group | Server, microseconds |

## Run it

```sh
cd app
npm install && npm run build && npm run dev     # http://localhost:8787 (Node 22, SQLite)
npm test                                        # money, races, sweeping, fraud and model parity
```

### Put it online

- **Cloudflare Pages, without a command line (how the live site runs):** `npm run pages`, zip the contents of `dist`, upload the zip as a Pages project, and add a D1 database binding named `DB`.
- **Cloudflare Workers:** `npx wrangler d1 create angpaw`, copy the id into `wrangler.toml`, then `npm run build && npx wrangler deploy`. A schedule in the same file empties closed packets every two minutes.
- **Any computer with Docker:** `docker compose up -d`. Data stays in `./data`.

### Check a running copy

```sh
node tests/live.mjs http://localhost:8787       # 40 phones race for 10 shares; every sen is counted
python3 tests/realbot.py                        # a real automated browser tries to open a sponsor drop, in eight styles
```

One packet opened by five friends takes 23 requests, 1,177 row reads and 153 row writes on Cloudflare's runtime (`tests/meter-worker.mjs`, `tests/meter-client.mjs`). The free plan's limit of 100,000 row writes a day is reached first, at about 650 packets a day.

## Folders

- `app/src/core.js` money, splitting, dealing and the steering test. `app/src/api.js` the whole service. `app/src/store.js` storage in memory, SQLite or D1.
- `app/src/cutout.js`, `app/src/pawnet.js`, `app/engine/` the on-device picture model.
- `app/src/wait.js`, `app/src/wait_model.json` the waiting model. `app/src/print.jsx` the print-at-home file, drawn on the buyer's device.
- `app/src/main.jsx`, `packet.jsx`, `rescue.jsx`, `sponsor.jsx`, `judges.jsx` the screens. `app/src/lang.js` English, Bahasa Malaysia and Chinese. The translations were drafted with AI and still need a native speaker's check.
- `ml` training, validation and simulations, with their results in `ml/out`. `notebook` every analysis in one place; `ml/make_evidence.py` and `ml/patch_paw.py` carry its results into the site.

## Data and licences

- Code: MIT. Documentation: CC BY 4.0.
- Defaults and Donations, replication data (Altmann et al., 2019): Harvard Dataverse doi:10.7910/DVN/DHKQ7B, CC0 1.0.
- Oxford-IIIT Pet Dataset (Parkhi et al., 2012), CC BY-SA 4.0. COCO 2017 annotations, CC BY 4.0.
- No PetFinder.my listing or photo is stored in this repository. Two small models that learned from the competition data are: the trees in `app/src/wait_model.json` and the cat-or-dog read-out in `app/public/pawcut.paw`. They were trained for the PetFinder.my AI Fur Good hackathon; train your own before any other use.
- The service never contacts petfinder.my.
