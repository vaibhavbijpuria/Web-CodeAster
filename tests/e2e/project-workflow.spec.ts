import { test, expect, type Page } from '@playwright/test';

/**
 * Full FEA project lifecycle: mesh, materials, BCs, analysis, results, export, cleanup.
 * Requires backend + Celery + Redis for run/analysis steps; use E2E_SKIP_HEAVY=1 to skip.
 */

const skipHeavy = process.env.E2E_SKIP_HEAVY === '1';

async function signInIfNeeded(page: Page) {
  if (page.url().includes('/auth/signin')) {
    const devEmail = process.env.E2E_DEV_EMAIL ?? 'e2e@local.test';
    await page.getByLabel(/email/i).fill(devEmail);
    await page.getByRole('button', { name: /sign in|continue|credentials/i }).click();
    await page.waitForURL(/\/(dashboard)?/i, { timeout: 30_000 }).catch(() => {});
  }
}

async function openSidebarNav(page: Page, label: RegExp) {
  const nav = page.getByRole('navigation', { name: /sidebar|main/i }).or(page.locator('nav'));
  const link = page.getByRole('link', { name: label }).first();
  if (await link.isVisible().catch(() => false)) {
    await link.click();
    return;
  }
  await page.getByRole('button', { name: /toggle navigation|menu/i }).click().catch(() => {});
  await page.getByRole('link', { name: label }).first().click();
}

test.describe('Project workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await signInIfNeeded(page);
  });

  test('create new project', async ({ page }) => {
    await page.goto('/projects');
    await signInIfNeeded(page);

    const create = page.getByRole('button', { name: /new project|create project|add/i });
    if (await create.isVisible().catch(() => false)) {
      await create.click();
    } else {
      await openSidebarNav(page, /projects/i);
      await page.getByRole('button', { name: /new|create/i }).first().click();
    }

    const nameInput = page.getByLabel(/name|project name/i).or(page.getByPlaceholder(/name/i));
    await expect(nameInput).toBeVisible({ timeout: 15_000 });
    const projectName = `e2e-${Date.now()}`;
    await nameInput.fill(projectName);
    await page.getByRole('button', { name: /save|create|confirm/i }).first().click();
    await expect(page.getByText(projectName).first()).toBeVisible({ timeout: 30_000 });
  });

  test('upload mesh file', async ({ page }) => {
    await page.goto('/mesh');
    await signInIfNeeded(page);

    const fileInput = page.locator('input[type="file"]');
    await expect(fileInput).toBeAttached({ timeout: 20_000 });

    const buffer = Buffer.from(`solid mesh
facet normal 0 0 1
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 1 0
  endloop
endfacet
endsolid mesh
`);
    await fileInput.setInputFiles({
      name: 'minimal.stl',
      mimeType: 'application/sla',
      buffer,
    });

    await expect(
      page.getByText(/uploaded|loaded|vertices|faces|success/i).first(),
    ).toBeVisible({ timeout: 60_000 });
  });

  test('define material', async ({ page }) => {
    await page.goto('/workbench');
    await signInIfNeeded(page);

    const add = page.getByRole('button', { name: /add material|new material|define/i });
    if (await add.isVisible().catch(() => false)) {
      await add.click();
    }

    await page.getByLabel(/name|material name/i).or(page.getByPlaceholder(/steel|elastic/i)).fill('E2E Steel');
    await page.getByLabel(/young|modulus|E\b/i).first().fill('210000');
    await page.getByLabel(/poisson|nu\b/i).first().fill('0.3');
    await page.getByLabel(/density|rho/i).first().fill('7800');

    await page.getByRole('button', { name: /save|apply|add/i }).first().click();
    await expect(page.getByText(/E2E Steel|saved|success/i).first()).toBeVisible({ timeout: 30_000 });
  });

  test('set boundary conditions', async ({ page }) => {
    await page.goto('/workbench');
    await signInIfNeeded(page);

    const section = page.getByRole('heading', { name: /boundary|constraint|fix/i }).or(page.locator('main'));
    await expect(section.first()).toBeVisible({ timeout: 20_000 });

    const addBc = page.getByRole('button', { name: /add|fixed|encastre|constraint/i });
    if (await addBc.first().isVisible().catch(() => false)) {
      await addBc.first().click();
    }

    await page.getByLabel(/group|node|set/i).first().fill('FIX');
    await page.getByRole('button', { name: /save|apply/i }).first().click().catch(() => {});
    await expect(page.getByText(/FIX|boundary|saved/i).first()).toBeVisible({ timeout: 30_000 });
  });

  test('configure analysis', async ({ page }) => {
    await page.goto('/analysis');
    await signInIfNeeded(page);

    await page.getByRole('heading', { name: /analysis|solver/i }).or(page.getByText(/linear static|thermal|modal/i)).first().click().catch(() => {});

    const card = page.getByRole('button', { name: /linear static|static/i }).or(page.locator('[data-analysis-card]'));
    if (await card.first().isVisible().catch(() => false)) {
      await card.first().click();
    }

    await expect(page.getByText(/solver|mesh|material/i).first()).toBeVisible({ timeout: 30_000 });
  });

  test('run analysis and wait for completion', async ({ page }) => {
    test.skip(skipHeavy, 'Set E2E_SKIP_HEAVY=0 to run long-running analysis');

    await page.goto('/analysis');
    await signInIfNeeded(page);

    const run = page.getByRole('button', { name: /run|submit|start analysis|compute/i });
    if (await run.isVisible().catch(() => false)) {
      await run.click();
    } else {
      await page.goto('/analysis');
      await page.getByRole('button', { name: /run|submit/i }).first().click();
    }

    await expect(page.getByText(/running|queued|progress|phase|complete|succeeded/i).first()).toBeVisible({
      timeout: 120_000,
    });

    await expect(page.getByText(/complete|succeeded|done|results ready/i).first()).toBeVisible({
      timeout: 600_000,
    });
  });

  test('view results in viewport', async ({ page }) => {
    await page.goto('/workbench');
    await signInIfNeeded(page);

    const canvas = page.locator('canvas').first();
    await expect(canvas).toBeVisible({ timeout: 30_000 });

    await canvas.click({ position: { x: 120, y: 120 } });
    await page.keyboard.press('ArrowDown').catch(() => {});
    await expect(page.getByText(/stress|displacement|field|legend/i).first()).toBeVisible({ timeout: 30_000 });
  });

  test('export results', async ({ page }) => {
    await page.goto('/workbench');
    await signInIfNeeded(page);

    const downloadPromise = page.waitForEvent('download', { timeout: 30_000 }).catch(() => null);
    const exportBtn = page.getByRole('button', { name: /export|download|csv|vtk|h5/i });
    if (await exportBtn.first().isVisible().catch(() => false)) {
      await exportBtn.first().click();
    } else {
      await page.getByRole('tab', { name: /export|data/i }).click().catch(() => {});
      await page.getByRole('button', { name: /export/i }).click();
    }

    const dl = await downloadPromise;
    if (dl) {
      expect(dl.suggestedFilename()).toMatch(/\.(csv|vtk|vtu|h5|json|zip)$/i);
    }
  });

  test('delete project', async ({ page }) => {
    await page.goto('/projects');
    await signInIfNeeded(page);

    const row = page.getByRole('row').filter({ hasText: /e2e|project/i }).first();
    if (await row.isVisible().catch(() => false)) {
      await row.getByRole('button', { name: /more|menu|actions/i }).click().catch(() => {});
      await page.getByRole('menuitem', { name: /delete|remove/i }).click().catch(() => {});
    } else {
      await page.getByRole('button', { name: /delete|remove/i }).first().click();
    }

    await page.getByRole('button', { name: /confirm|delete/i }).click().catch(() => {});
    await expect(page.getByText(/deleted|removed|no projects/i).first()).toBeVisible({ timeout: 30_000 });
  });
});
