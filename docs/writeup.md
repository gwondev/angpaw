## The idea

Every festive season, Malaysian families send each other digital money packets in WhatsApp groups. AngPaw turns that habit into funding for rescues.

You put a photo of your own pet on a packet, fill it with, say, RM 20, and send it to the family chat. Each friend who opens it finds a share inside. It is not cash for them. They are dealt three rescue animals and choose which one their share feeds. Then they are invited to put their own pet on the next packet.

One person pays. Five friends meet a rescue, and it costs them nothing.

**Try it:** https://angpaw.pages.dev (no login; open a packet as several friends, then send 12 bots at a sponsor's drop).

Festive giving to animals already works here on paper. In 2018 the PAWS shelter in Petaling Jaya sold printed "Pawsperity" ang pows to support its 500 animals. In 2021, 65 cat lovers in Singapore pooled S$4,451 in a day to give 18 cat feeders ang pows. AngPaw removes the printing and lets the receiver choose.

## Who pays, and how the money arrives

- **Pet owners** fill packets for Chinese New Year, Raya, Deepavali, birthdays, or as a *belanja*, an everyday treat.
- **Brands** fill "drops" for visitors. Malaysian banks and retailers already hand out printed packets every season. A drop shows how many people opened it.
- **Friends** can add a little of their own.

The packet goes to a checked need, priced from SPCA Selangor's published clinic rates (cat neutering RM 120, dog RM 180, vaccination RM 50). PetFinder.my receives a share that the sender sees and can change. Shares left unopened after 48 hours go to the animals with the greatest need, so nothing is stranded.

Simulated in the demo: every payment, the payouts to rescuers, the animals, rescuers and sponsors. Real: the models, the packet logic, the ledger and the fraud checks.

## Where machine learning does the work

**1. Cutting out the pet (on the phone).** The packet only works if any pet photo becomes a clean sticker. One 2.9-million-parameter network finds the outline, the head (so the goat horns sit where they should), and whether it is a cat or a dog, and it turns away photos without a pet. On photos it had never seen, its cut-out overlaps the true outline by 96% (81% on busy everyday photos). A general background remover of similar size, U²-Net small, reaches 87% and 60%. It takes 0.3 to 0.9 seconds in a browser on a two-core computer, on a 12 KB WebAssembly runtime we wrote for it. The photo never leaves the phone; only the sticker is sent. Telling cat from dog matters in Malaysia, because a dog does not belong on a Raya packet. On 2,486 unseen dog photos, 0.1% slipped through, and an owner can correct a wrong guess.

**2. What to suggest.** Instead of guessing, we used a randomized experiment from a large online giving platform: 684,048 visits to its donation page, with 12 versions assigned by chance (Altmann et al. 2019, CC0). Suggesting a 15% share for the platform instead of 5% raised the platform's income by 80% (95% interval 65% to 95%), and the causes received no less. A high suggested gift (€50) lost 4% of givers and raised nothing extra. So AngPaw starts low on the gift and suggests 15% for PetFinder.my.

Festive amounts such as RM 28 or RM 88 were never tested, so we built a small response model and scored it on suggestions it had not seen. It beat a no-effect model clearly and a flat-effect model in 14 of 18 held-out cells, though the second advantage is not statistically certain. A policy that picks a different suggestion for each page type did not beat a single good one, so we did not ship it.

**3. Which three animals to deal.** Animals likely to wait longest are dealt more often. On the competition's 14,993 listings, with no rescuer in both training and test, the waiting model reaches AUC 0.73 against 0.70 for logistic regression and 0.64 for age alone. When it says 50%, 50% did wait, and it stays within three points across all ten groups. Eight more listing fields would lift it to 0.75. The score only changes how often an animal is dealt, one card in five is pure chance, and no animal is ever hidden.

**4. Protecting sponsors.** Because hands are random, a rescuer who sends helpers to a drop can steer only about 10% of what they touch, against 100% if visitors could pick any animal. Our first detector still missed almost everything, because it learned from the cheating it was meant to find. Now family packets, where nobody gains by cheating, act as the control group. In simulation it catches a drop where 40% of openers are helpers after about 500 opens, and wrongly holds 0.1% to 0.2% of honest rescuers. At 10% helpers it usually does not notice, and the loss is then about 1% of the drop. Held money waits for a person to check it; it is never lost. We also sent a real automated browser at the demo 40 times, in eight styles. Seven styles were stopped every time. The eighth hid its automation flag and moved the mouse like a person, and it always got through, which is why the hands are random.

## What it costs, and what it could raise

| Per 1,000 active users a month | Middle estimate | Range (5% to 95%) |
|---|---|---|
| To the animals | RM 327 | RM 140 to RM 676 |
| To PetFinder.my, after bank fees | RM 30 | RM 13 to RM 61 |
| People who meet a rescue without paying | 27 | 10 to 72 |
| Running the models | RM 0 | on the visitor's phone |
| Hosting | RM 0 | Cloudflare's free plan carries about 650 packets a day |

We measured hosting on Cloudflare's own runtime: one packet opened by five friends takes 23 requests, 1,177 row reads and 153 row writes, and the write limit is the first one reached. The next plan costs US$5 a month.

The money rows are ranges built from stated assumptions, not results. The biggest unknown is how many people send a packet; the demo has sliders for every assumption (they start at RM 308 and RM 43).

One payment also carries several givers. Paid by card, a RM 20 packet costs RM 1.28 in fees; five separate RM 4 gifts would cost RM 5.28.

## Why people would do it

Money packets sent in chats invite more of them. A study of 36 million chat-app packets found that each extra dollar received led people to send 18 cents more to the group within a day, with a clear effect in family groups and a stronger one in festive seasons and for whoever drew the largest share. That is why AngPaw has random shares and a "luckiest paw". Our friends cannot keep the money, so the effect may be smaller. The demo already counts what a pilot needs: how many shares are opened, how many friends choose, and how many send a packet on.

Every screen a sender or a friend sees works in English, Bahasa Malaysia and Chinese, because family chats do too.

## Limits

- No Malaysian donor has used this yet. The giving experiment ran in euros, on a website. A pilot with real families comes next.
- The cut-out is weakest on busy photos where the pet is small, half hidden or one of several.
- The Malay and Chinese texts were drafted with AI and still need a native speaker.
- Holding money for others needs a licensed payment partner, and rescuers must be verified by people.

## Links

- Live demo: https://angpaw.pages.dev
- Code (MIT): https://github.com/gwondev/angpaw
- Every analysis, run on the competition data: the attached notebook

AI assistants wrote most of the code, text and translations under the entrant's direction. The video's voice is synthetic. Pet photos in the demo: Oxford-IIIT Pet Dataset, CC BY-SA 4.0. The demo never contacts petfinder.my.
