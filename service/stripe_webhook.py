"""Stripe webhook handler for credit purchases."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid

import boto3
import stripe

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource("dynamodb")
USERS_TABLE = os.environ.get("USERS_TABLE", "pdf2epub-users")
STRIPE_SECRET = os.environ.get("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET = os.environ.get("STRIPE_WEBHOOK_SECRET", "")

CREDIT_PACKS = {
    "price_100": 100,
    "price_500": 500,
    "price_2000": 2000,
}


def _response(status: int, body: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def handle_webhook(event, context):
    """Process Stripe checkout.session.completed events to add credits."""
    stripe.api_key = STRIPE_SECRET
    payload = event.get("body", "")
    sig = (event.get("headers") or {}).get("stripe-signature", "")

    try:
        evt = stripe.Webhook.construct_event(payload, sig, STRIPE_WEBHOOK_SECRET)
    except (ValueError, stripe.error.SignatureVerificationError) as e:
        logger.warning("Webhook signature verification failed: %s", e)
        return _response(400, {"error": "Invalid signature"})

    if evt["type"] == "checkout.session.completed":
        session = evt["data"]["object"]
        _fulfill_order(session)
    elif evt["type"] == "customer.subscription.deleted":
        logger.info("Subscription cancelled: %s", evt["data"]["object"]["id"])

    return _response(200, {"received": True})


def _fulfill_order(session: dict) -> None:
    """Add credits to user account after successful payment."""
    customer_email = session.get("customer_email") or session.get("customer_details", {}).get("email")
    metadata = session.get("metadata", {})
    api_key = metadata.get("api_key")

    if not api_key:
        logger.error("No api_key in session metadata: %s", session["id"])
        return

    # Determine credits from line items
    line_items = stripe.checkout.Session.list_line_items(session["id"])
    total_credits = 0
    for item in line_items.get("data", []):
        price_id = item.get("price", {}).get("id", "")
        qty = item.get("quantity", 1)
        for pack_key, credits in CREDIT_PACKS.items():
            if pack_key in price_id:
                total_credits += credits * qty
                break

    if total_credits == 0:
        credits_from_meta = metadata.get("credits")
        if credits_from_meta:
            total_credits = int(credits_from_meta)

    if total_credits == 0:
        logger.error("Could not determine credits for session %s", session["id"])
        return

    table = dynamodb.Table(USERS_TABLE)
    table.update_item(
        Key={"api_key": api_key},
        UpdateExpression="SET credits = if_not_exists(credits, :zero) + :c, email = :e",
        ExpressionAttributeValues={
            ":c": total_credits,
            ":zero": 0,
            ":e": customer_email or "",
        },
    )
    logger.info("Added %d credits to %s (session %s)", total_credits, api_key[:8], session["id"])


def create_checkout(event, context):
    """Create a Stripe Checkout session for buying credits."""
    stripe.api_key = STRIPE_SECRET

    headers = event.get("headers") or {}
    api_key = headers.get("x-api-key") or headers.get("X-Api-Key")
    if not api_key:
        return _response(401, {"error": "Missing X-Api-Key header"})

    body = json.loads(event.get("body") or "{}")
    pack = body.get("pack", "100")
    base_url = body.get("base_url", "https://pdf2epub.example.com")

    pack_config = {
        "100": {"credits": 100, "price": 200, "name": "100 Page Credits"},
        "500": {"credits": 500, "price": 800, "name": "500 Page Credits"},
        "2000": {"credits": 2000, "price": 2500, "name": "2000 Page Credits"},
    }

    if pack not in pack_config:
        return _response(400, {"error": f"Invalid pack. Choose from: {list(pack_config.keys())}"})

    cfg = pack_config[pack]
    session = stripe.checkout.Session.create(
        payment_method_types=["card"],
        line_items=[{
            "price_data": {
                "currency": "usd",
                "product_data": {"name": cfg["name"]},
                "unit_amount": cfg["price"],
            },
            "quantity": 1,
        }],
        mode="payment",
        success_url=f"{base_url}/success?session_id={{CHECKOUT_SESSION_ID}}",
        cancel_url=f"{base_url}/cancel",
        metadata={"api_key": api_key, "credits": str(cfg["credits"])},
    )

    return _response(200, {
        "checkout_url": session.url,
        "credits": cfg["credits"],
        "price_usd": cfg["price"] / 100,
    })


def create_api_key(event, context):
    """Create a new user account with an API key. Free 10-page trial."""
    body = json.loads(event.get("body") or "{}")
    email = body.get("email")
    if not email or "@" not in email:
        return _response(400, {"error": "Valid email required"})

    table = dynamodb.Table(USERS_TABLE)

    # Check for existing account
    resp = table.scan(
        FilterExpression="email = :e",
        ExpressionAttributeValues={":e": email},
        Limit=1,
    )
    if resp.get("Items"):
        return _response(409, {"error": "Account already exists for this email"})

    api_key = f"p2e_{uuid.uuid4().hex}"
    table.put_item(Item={
        "api_key": api_key,
        "email": email,
        "credits": 10,  # free trial
        "created_at": int(time.time()),
    })

    return _response(201, {
        "api_key": api_key,
        "credits": 10,
        "message": "Account created with 10 free page credits",
    })
