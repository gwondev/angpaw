FROM node:22-slim
WORKDIR /app
COPY package.json build.mjs ./
RUN npm install --no-audit --no-fund
COPY src ./src
COPY server ./server
COPY public ./public
RUN node build.mjs && mkdir -p /data && chown node /data
USER node
ENV PORT=8787 DB=/data/angpaw.db
EXPOSE 8787
HEALTHCHECK CMD node -e "fetch('http://localhost:8787/api/animals').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "server/node.mjs"]
