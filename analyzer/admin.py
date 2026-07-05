from django.contrib import admin

from .models import Feedback


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ("id", "sentiment", "confidence", "short_text", "user", "created_at")
    list_filter = ("sentiment", "created_at")
    search_fields = ("text",)
    date_hierarchy = "created_at"
    readonly_fields = ("created_at",)

    @admin.display(description="text")
    def short_text(self, obj):
        return (obj.text[:60] + "...") if len(obj.text) > 60 else obj.text
